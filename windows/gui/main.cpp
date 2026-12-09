// main.cpp - OpenVectorBlur for Windows: Dear ImGui interface on GLFW + OpenGL 3.3 core.
//
// Port of MainActivity.kt / CreditsActivity.kt. The window has the same controls, labels and texts
// as the Android app: Select Video, a preview with the blur applied, a timeline, Blur Amount,
// Sensitivity, Samples, the two switches (Overlay tracking, Fine detail), Export RSMB Video with a
// progress bar and live frames, and a Credits screen.
//
// Threads
//   * UI thread (this file's main loop): ImGui, the preview renderer (OpenGL context #1), file dialogs.
//   * Preview worker: decodes the frame at the timeline position and computes the optical flow
//     (CPU only). Newest request wins, so dragging a slider never queues work. The result is
//     uploaded to OpenGL by the UI thread; Blur Amount and Samples only re-render (cached flow).
//   * Export job: its own thread with its own hidden OpenGL context (#2): decode -> flow -> blur
//     -> encode. The UI keeps running and shows live frames and the progress.
// Row order is top-down everywhere; rotated videos are rotated only when drawn.

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include "imgui.h"
#if __has_include("backends/imgui_impl_glfw.h")
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"
#else
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#endif

#if __has_include("tinyfiledialogs.h")
#include "tinyfiledialogs.h"
#else
#include "tinyfiledialogs/tinyfiledialogs.h"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "blur_renderer.h"
#include "flow_engine.h"
#include "video_io.h"
#include "worker.h"

#ifndef OVB_VERSION
#define OVB_VERSION "1.2.0-win1"
#endif

namespace fs = std::filesystem;

namespace {

constexpr int kPreviewMaxDim = 1920;            // long-edge cap of the preview (as on Android)
constexpr double kFlowDebounceSeconds = 0.150;  // update once the controls rested this long (as on Android)
constexpr double kFlowThrottleSeconds = 0.350;  // ...and at most this often while still dragging
constexpr int kLiveMaxDim = 960;                // size of the live frames shown during the export
constexpr const char* kLogFileName = "OpenVectorBlur.log";

// ---------------------------------------------------------------------------------------
// Strings and paths (UTF-8 everywhere)
// ---------------------------------------------------------------------------------------

std::string strf(const char* f, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

std::string firstLine(const std::string& s) {
    const size_t p = s.find('\n');
    return p == std::string::npos ? s : s.substr(0, p);
}

// "m:ss.mmm", exactly like the Android timeline label.
std::string formatTime(int64_t ms) {
    if (ms < 0) ms = 0;
    const int64_t totalSec = ms / 1000;
    return strf("%d:%02d.%03d", static_cast<int>(totalSec / 60), static_cast<int>(totalSec % 60),
                static_cast<int>(ms % 1000));
}

fs::path toPath(const std::string& utf8) { return fs::u8path(utf8); }
std::string fileNameOf(const std::string& utf8) { return toPath(utf8).filename().u8string(); }
std::string dirOf(const std::string& utf8) { return toPath(utf8).parent_path().u8string(); }
std::string joinPath(const std::string& dir, const std::string& name) { return (toPath(dir) / toPath(name)).u8string(); }

bool endsWithNoCase(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    for (size_t i = 0; i < suffix.size(); ++i) {
        const char a = s[s.size() - suffix.size() + i];
        const char b = suffix[i];
        if (std::tolower(static_cast<unsigned char>(a)) != std::tolower(static_cast<unsigned char>(b))) return false;
    }
    return true;
}

// "20261207_160238", used for the default export file name like the Android app.
std::string fileStamp() {
    const std::time_t t = std::time(nullptr);
    std::tm tmv{};
#ifdef _WIN32
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    return strf("%04d%02d%02d_%02d%02d%02d", tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday, tmv.tm_hour,
                tmv.tm_min, tmv.tm_sec);
}

#ifdef _WIN32
std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), &w[0], n);
    return w;
}

std::string wideToUtf8(const std::wstring& w) {
    if (w.empty()) return std::string();
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return std::string();
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), &s[0], n, nullptr, nullptr);
    return s;
}
#endif

std::string exeDirUtf8() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 2] = {0};
    const DWORD cap = static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]));
    const DWORD n = GetModuleFileNameW(nullptr, buf, cap);
    if (n == 0 || n >= cap) return ".";
    std::wstring w(buf, n);
    const size_t pos = w.find_last_of(L"\\/");
    if (pos != std::wstring::npos) w.resize(pos);
    return wideToUtf8(w);
#else
    return ".";
#endif
}

std::string tempDirUtf8() {
    std::error_code ec;
    const fs::path p = fs::temp_directory_path(ec);
    return ec ? std::string(".") : p.u8string();
}

FILE* openAppend(const std::string& utf8Path) {
#ifdef _WIN32
    return _wfopen(utf8ToWide(utf8Path).c_str(), L"ab");
#else
    return std::fopen(utf8Path.c_str(), "ab");
#endif
}

// ---------------------------------------------------------------------------------------
// Log file next to the executable: "[HH:mm:ss.mmm] text", flushed after every line.
// Everything the user sees in the status line is also written here, with full details.
// ---------------------------------------------------------------------------------------

class AppLog {
public:
    ~AppLog() {
        if (file_) std::fclose(file_);
    }

    void open() {
        std::lock_guard<std::mutex> lock(m_);
        std::string path = joinPath(exeDirUtf8(), kLogFileName);
        rotateIfLarge(path);
        file_ = openAppend(path);
        if (!file_) {   // e.g. the program sits in a read-only folder: use the temp folder
            path = joinPath(tempDirUtf8(), kLogFileName);
            rotateIfLarge(path);
            file_ = openAppend(path);
        }
        path_ = path;
    }

    void setConsole(bool on) {
        std::lock_guard<std::mutex> lock(m_);
        console_ = on;
    }

    bool isOpen() const {
        std::lock_guard<std::mutex> lock(m_);
        return file_ != nullptr;
    }

    std::string path() const {
        std::lock_guard<std::mutex> lock(m_);
        return path_;
    }

    void write(const std::string& line) {
        const std::string text = timestamp() + " " + line + "\n";
        std::lock_guard<std::mutex> lock(m_);
        if (file_) {
            std::fputs(text.c_str(), file_);
            std::fflush(file_);
        }
        if (console_) {
            std::fputs(text.c_str(), stdout);
            std::fflush(stdout);
        }
    }

private:
    static std::string timestamp() {
        using namespace std::chrono;
        const auto now = system_clock::now();
        const std::time_t t = system_clock::to_time_t(now);
        const int ms = static_cast<int>(duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000);
        std::tm tmv{};
#ifdef _WIN32
        localtime_s(&tmv, &t);
#else
        localtime_r(&t, &tmv);
#endif
        return strf("[%02d:%02d:%02d.%03d]", tmv.tm_hour, tmv.tm_min, tmv.tm_sec, ms);
    }

    // Keeps the log from growing forever: above 1 MB the old file becomes "<name>.old".
    static void rotateIfLarge(const std::string& path) {
        std::error_code ec;
        const std::uintmax_t size = fs::file_size(toPath(path), ec);
        if (!ec && size > 1024u * 1024u) {
            fs::remove(toPath(path + ".old"), ec);
            fs::rename(toPath(path), toPath(path + ".old"), ec);
        }
    }

    mutable std::mutex m_;
    FILE* file_ = nullptr;
    std::string path_;
    bool console_ = false;
};

AppLog gLog;

void logLine(const std::string& s) { gLog.write(s); }

#ifdef _WIN32
// When started from PowerShell / cmd, print to that console too (the program itself has no console window).
bool attachParentConsole() {
    if (!AttachConsole(ATTACH_PARENT_PROCESS)) return false;
    FILE* f = nullptr;
    freopen_s(&f, "CONOUT$", "w", stdout);
    freopen_s(&f, "CONOUT$", "w", stderr);
    return true;
}
#else
bool attachParentConsole() { return false; }
#endif

// ---------------------------------------------------------------------------------------
// A plain RGBA OpenGL texture owned by the UI thread (the live frames of the export)
// ---------------------------------------------------------------------------------------

class GlTexture {
public:
    ~GlTexture() { release(); }   // the context must still be current

    void upload(const uint8_t* rgba, int w, int h) {
        GLint prevTex = 0, prevAlign = 4, prevRow = 0;
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &prevAlign);
        glGetIntegerv(GL_UNPACK_ROW_LENGTH, &prevRow);
        if (!id_) glGenTextures(1, &id_);
        glBindTexture(GL_TEXTURE_2D, id_);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        if (w != w_ || h != h_) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            w_ = w;
            h_ = h;
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        }
        glPixelStorei(GL_UNPACK_ALIGNMENT, prevAlign);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, prevRow);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));
    }

    void release() {
        if (id_) glDeleteTextures(1, &id_);
        id_ = 0;
        w_ = h_ = 0;
    }

    GLuint id() const { return id_; }
    int width() const { return w_; }
    int height() const { return h_; }

private:
    GLuint id_ = 0;
    int w_ = 0;
    int h_ = 0;
};

// Draws a top-down RGBA texture, centred and as large as possible inside the area, rotated clockwise
// by 0 / 90 / 180 / 270 degrees (the rotation flag of the video). Rotation 0 is a plain ImGui::Image.
void drawFrameImage(GLuint tex, int texW, int texH, int rotationCw, ImVec2 areaPos, ImVec2 areaSize) {
    if (!tex || texW <= 0 || texH <= 0 || areaSize.x < 1.0f || areaSize.y < 1.0f) return;
    const bool swapped = (rotationCw == 90 || rotationCw == 270);
    const float dw = static_cast<float>(swapped ? texH : texW);
    const float dh = static_cast<float>(swapped ? texW : texH);
    const float scale = std::min(areaSize.x / dw, areaSize.y / dh);
    const ImVec2 size(dw * scale, dh * scale);
    const ImVec2 p0(areaPos.x + (areaSize.x - size.x) * 0.5f, areaPos.y + (areaSize.y - size.y) * 0.5f);
    const ImTextureID id = (ImTextureID)(intptr_t)tex;

    ImGui::SetCursorScreenPos(p0);
    if (rotationCw == 0) {
        ImGui::Image(id, size);
        return;
    }
    // Corners of the displayed rectangle: top-left, top-right, bottom-right, bottom-left.
    const ImVec2 a(p0.x, p0.y), b(p0.x + size.x, p0.y), c(p0.x + size.x, p0.y + size.y), d(p0.x, p0.y + size.y);
    // Which texture corner (u, v; v = 0 is the first, top row) lands on each of them.
    ImVec2 uvA(0, 0), uvB(1, 0), uvC(1, 1), uvD(0, 1);
    if (rotationCw == 90) {
        uvA = ImVec2(0, 1); uvB = ImVec2(0, 0); uvC = ImVec2(1, 0); uvD = ImVec2(1, 1);
    } else if (rotationCw == 180) {
        uvA = ImVec2(1, 1); uvB = ImVec2(0, 1); uvC = ImVec2(0, 0); uvD = ImVec2(1, 0);
    } else if (rotationCw == 270) {
        uvA = ImVec2(1, 0); uvB = ImVec2(1, 1); uvC = ImVec2(0, 1); uvD = ImVec2(0, 0);
    }
    ImGui::GetWindowDrawList()->AddImageQuad(id, a, b, c, d, uvA, uvB, uvC, uvD, IM_COL32_WHITE);
    ImGui::Dummy(size);   // submit an item so ImGui knows the area is used
}

// ---------------------------------------------------------------------------------------
// Settings and the data passed between threads
// ---------------------------------------------------------------------------------------

// Defaults and ranges are those of the Android app (the two switches default to on there as well).
struct Params {
    float blur = 0.5f;          // Blur Amount 0 .. 1.5
    float sensitivity = 0.75f;  // Sensitivity 0 .. 1
    int samples = 16;           // Samples 8 .. 32
    bool overlay = true;        // Overlay tracking
    bool fine = true;           // Fine detail
};

struct PreviewRequest {
    std::string openPath;       // non-empty: open this video first
    int64_t timeMs = 0;
    float sensitivity = 0.75f;
    bool overlay = true;
    bool fine = true;
};

struct PreviewResult {
    bool ok = false;
    std::string error;
    bool opened = false;        // the answer to an "open" request
    ovb::VideoInfo info;        // valid when opened
    ovb::FramePtr frame;        // the frame at the requested time (preview size)
    std::vector<float> vectors; // fx, fy, bx, by per pixel for that frame
    double decodeMs = 0.0;
    double flowMs = 0.0;
};

using PreviewWorker = ovb_gui::LatestRequestWorker<PreviewRequest, PreviewResult>;

double millisSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Runs on the preview worker thread. CPU only (no OpenGL): decode + optical flow.
class PreviewBackend {
public:
    void compute(const PreviewRequest& req, PreviewResult& res) {
        try {
            std::string err;
            if (!req.openPath.empty()) {
                // Open into a fresh object so that a failed open keeps the previous video usable.
                std::unique_ptr<ovb::VideoSource> fresh(new ovb::VideoSource());
                if (!fresh->open(req.openPath, &err)) {
                    res.error = err;
                    return;
                }
                source_ = std::move(fresh);
                res.opened = true;
                res.info = source_->info();
            }
            if (!source_ || !source_->isOpen()) {
                res.error = "No video is open";
                return;
            }
            if (!ovb::flowConfigure(req.overlay, req.fine, &err)) {
                res.error = "Optical flow settings failed: " + err;
                return;
            }

            const auto t0 = std::chrono::steady_clock::now();
            ovb::FrameWindow win;
            if (!source_->decodeWindowAt(req.timeMs, kPreviewMaxDim, win, &err)) {
                res.error = err;
                return;
            }
            res.decodeMs = millisSince(t0);

            const int w = win.curr->width;
            const int h = win.curr->height;
            res.vectors.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0.0f);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ovb::flowComputeBidirectional(win.prev->gray.data(), win.curr->gray.data(), win.next->gray.data(),
                                               w, h, req.sensitivity, res.vectors.data(), res.vectors.size(), &err)) {
                res.error = "Optical flow failed: " + err;
                return;
            }
            res.flowMs = millisSince(t1);
            res.frame = win.curr;
            res.ok = true;
            if (res.decodeMs + res.flowMs > 1500.0) {
                logLine(strf("slow preview: decode %.0f ms + flow %.0f ms at %dx%d", res.decodeMs, res.flowMs, w, h));
            }
        } catch (const std::exception& e) {
            res.ok = false;
            res.error = std::string("Preview failed: ") + e.what();
        } catch (...) {
            res.ok = false;
            res.error = "Preview failed: unknown error";
        }
    }

private:
    std::unique_ptr<ovb::VideoSource> source_;
};

// ---------------------------------------------------------------------------------------
// Export: runs on its own thread with its own (hidden) OpenGL context
// ---------------------------------------------------------------------------------------

struct ExportShared {
    std::atomic<int64_t> done{0};
    std::atomic<int64_t> total{0};
    std::mutex m;                        // protects everything below
    std::vector<uint8_t> liveRgba;       // latest live frame (RGBA, top-down)
    int liveW = 0;
    int liveH = 0;
    uint64_t liveVersion = 0;
    ovb::ExportResult result;
};

// What exportVideo() calls for every frame: optical flow + GPU blur, like the Android export loop.
class BlurExportProcessor : public ovb::FrameProcessor {
public:
    BlurExportProcessor(ExportShared& shared, const Params& p) : sh_(shared), p_(p) {}

    bool begin(const ovb::VideoInfo& info, std::string* err) override {
        w_ = info.width;
        h_ = info.height;
        if (!ovb::flowConfigure(p_.overlay, p_.fine, err)) return false;
        if (!renderer_.init(w_, h_, err)) return false;
        vectors_.assign(static_cast<size_t>(w_) * static_cast<size_t>(h_) * 4u, 0.0f);
        lastLive_ = std::chrono::steady_clock::now() - std::chrono::seconds(1);
        logLine(strf("export: %dx%d, blur %.2f, sensitivity %.2f, samples %d, overlay %s, fine detail %s", w_, h_,
                     p_.blur, p_.sensitivity, p_.samples, p_.overlay ? "on" : "off", p_.fine ? "on" : "off"));
        return true;
    }

    bool process(const ovb::Frame& prev, const ovb::Frame& curr, const ovb::Frame& next, uint8_t* out,
                 std::string* err) override {
        if (!ovb::flowComputeBidirectional(prev.gray.data(), curr.gray.data(), next.gray.data(), w_, h_,
                                           p_.sensitivity, vectors_.data(), vectors_.size(), err)) {
            *err = "Optical flow failed: " + *err;
            return false;
        }
        if (!renderer_.draw(curr.rgba.data(), vectors_.data(), p_.blur, p_.samples, err)) {
            *err = "Blur rendering failed: " + *err;
            return false;
        }
        if (!renderer_.readPixels(out, static_cast<size_t>(w_) * static_cast<size_t>(h_) * 4u, err)) {
            *err = "Reading the rendered frame failed: " + *err;
            return false;
        }

        // A live frame for the UI about every 100 ms (cosmetic: a failure here is ignored).
        const auto now = std::chrono::steady_clock::now();
        if (now - lastLive_ >= std::chrono::milliseconds(100)) {
            lastLive_ = now;
            int lw = 0, lh = 0;
            std::string liveErr;
            if (renderer_.readPixelsScaled(kLiveMaxDim, live_, lw, lh, &liveErr)) {
                std::lock_guard<std::mutex> lock(sh_.m);
                sh_.liveRgba = live_;
                sh_.liveW = lw;
                sh_.liveH = lh;
                ++sh_.liveVersion;
            }
        }
        return true;
    }

    // Called by exportVideo() while this thread's OpenGL context is still current.
    void end() override { renderer_.release(); }

private:
    ExportShared& sh_;
    Params p_;
    ovb::BlurRenderer renderer_;
    std::vector<float> vectors_;
    std::vector<uint8_t> live_;
    std::chrono::steady_clock::time_point lastLive_;
    int w_ = 0;
    int h_ = 0;
};

void wakeUi() { glfwPostEmptyEvent(); }

// The export thread's body.
void runExportJob(GLFWwindow* ctxWindow, const std::string& inPath, const std::string& outPath, const Params& p,
                  ExportShared& sh, const std::atomic<bool>& cancel) {
    glfwMakeContextCurrent(ctxWindow);
    ovb::ExportResult r;
    try {
        BlurExportProcessor proc(sh, p);   // destroyed before the context is released
        ovb::ExportOptions opt;            // hardware encoders first, x264 as the fallback; audio is copied
        auto progress = [&](int64_t done, int64_t total) {
            sh.done.store(done);
            sh.total.store(total);
            wakeUi();
        };
        r = ovb::exportVideo(inPath, outPath, proc, opt, progress, &cancel);
    } catch (const std::exception& e) {
        r = ovb::ExportResult();
        r.error = std::string("Unexpected error during the export: ") + e.what();
    } catch (...) {
        r = ovb::ExportResult();
        r.error = "Unexpected error during the export";
    }
    glfwMakeContextCurrent(nullptr);
    std::lock_guard<std::mutex> lock(sh.m);
    sh.result = r;
}

void onGlfwError(int code, const char* description) {
    logLine(strf("GLFW error 0x%X: %s", static_cast<unsigned>(code), description ? description : "?"));
}

void fatalMessage(const std::string& msg) {
    logLine("FATAL: " + msg);
    tinyfd_messageBox("OpenVectorBlur", msg.c_str(), "ok", "error", 1);
}

// ---------------------------------------------------------------------------------------
// The application
// ---------------------------------------------------------------------------------------

class App {
public:
    bool init() {
        gLog.open();
        logLine(strf("OpenVectorBlur %s starting", OVB_VERSION));
        logLine("log file: " + gLog.path());
        ovb::setVideoLogSink([](const std::string& l) { logLine(l); });

        glfwSetErrorCallback(onGlfwError);
        if (!glfwInit()) {
            fatalMessage("Could not start the window system (GLFW).");
            return false;
        }
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
        const std::string title = std::string("OpenVectorBlur ") + OVB_VERSION;
        window_ = glfwCreateWindow(1180, 720, title.c_str(), nullptr, nullptr);
        if (!window_) {
            fatalMessage("OpenVectorBlur needs a graphics driver that supports OpenGL 3.3.\n\n"
                         "Please install the latest driver of your graphics card. Remote desktop sessions and "
                         "virtual machines usually do not provide OpenGL 3.3.");
            glfwTerminate();
            return false;
        }
        glfwMakeContextCurrent(window_);
        glfwSwapInterval(1);
        glfwSetWindowSizeLimits(window_, 860, 560, GLFW_DONT_CARE, GLFW_DONT_CARE);

        glewExperimental = GL_TRUE;   // required for core profiles
        const GLenum ge = glewInit();
        if (ge != GLEW_OK) {
            fatalMessage(std::string("Could not load the OpenGL functions: ") +
                         reinterpret_cast<const char*>(glewGetErrorString(ge)));
            return false;
        }
        while (glGetError() != GL_NO_ERROR) {
        }   // glewInit() can leave a harmless error behind on core profiles
        auto glString = [](GLenum e) {
            const GLubyte* s = glGetString(e);
            return std::string(s ? reinterpret_cast<const char*>(s) : "?");
        };
        logLine("OpenGL " + glString(GL_VERSION) + " | " + glString(GL_RENDERER) + " | " + glString(GL_VENDOR) +
                " | GLSL " + glString(GL_SHADING_LANGUAGE_VERSION));

        // ---- Dear ImGui ----
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;   // no imgui.ini next to the program
        float sx = 1.0f, sy = 1.0f;
        glfwGetWindowContentScale(window_, &sx, &sy);
        dpiScale_ = std::max(1.0f, sx);
        setupFont();
        ImGui::StyleColorsDark();
        ImGuiStyle& style = ImGui::GetStyle();
        style.FrameRounding = 4.0f;
        style.GrabRounding = 4.0f;
        style.ScaleAllSizes(dpiScale_);
        ImGui_ImplGlfw_InitForOpenGL(window_, true);
        ImGui_ImplOpenGL3_Init("#version 330 core");

#ifdef _WIN32
        tinyfd_winUtf8 = 1;   // file dialogs exchange UTF-8 paths
#endif

        // ---- engines and workers ----
        std::string err;
        if (!ovb::flowInit(&err)) {
            fatalMessage("The optical flow engine could not start: " + err);
            return false;
        }
        previewWorker_.reset(new PreviewWorker(
            [this](const PreviewRequest& r, PreviewResult& res) { backend_.compute(r, res); }, [] { wakeUi(); }));

        setStatus("Ready. Select a video to start.");
        return true;
    }

    void run() {
        while (true) {
            const bool animating = opening_ || exporting_ || flowDirty_ || (previewWorker_ && previewWorker_->busy());
            glfwWaitEventsTimeout(animating ? 0.016 : 0.1);   // workers wake us with glfwPostEmptyEvent()

            if (glfwWindowShouldClose(window_)) {
                if (!exporting_) break;
                // Closing during an export: stop it first, then close by itself.
                glfwSetWindowShouldClose(window_, GLFW_FALSE);
                if (!closeRequested_) {
                    closeRequested_ = true;
                    job_.requestCancel();
                    setStatus("Stopping the export...");
                }
            }
            if (glfwGetWindowAttrib(window_, GLFW_ICONIFIED)) {
                pollPreview();
                pollExport();
                continue;
            }

            pollPreview();
            pollExport();
            maybePostPreview();

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            drawUi();
            ImGui::Render();

            int fbW = 0, fbH = 0;
            glfwGetFramebufferSize(window_, &fbW, &fbH);
            glViewport(0, 0, fbW, fbH);
            glClearColor(0.07f, 0.07f, 0.08f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window_);

            runPendingDialogs();   // native dialogs block, so they run outside the ImGui frame
        }
    }

    void shutdown() {
        logLine("shutting down");
        if (previewWorker_) previewWorker_->stop();
        if (job_.running()) job_.requestCancel();
        job_.join();
        if (exportCtx_) {
            glfwDestroyWindow(exportCtx_);
            exportCtx_ = nullptr;
        }
        if (window_) glfwMakeContextCurrent(window_);
        renderer_.release();
        liveTex_.release();
        if (ImGui::GetCurrentContext()) {
            ImGui_ImplOpenGL3_Shutdown();
            ImGui_ImplGlfw_Shutdown();
            ImGui::DestroyContext();
        }
        if (window_) glfwDestroyWindow(window_);
        window_ = nullptr;
        glfwTerminate();
    }

private:
    // ---- status line ----
    void setStatus(const std::string& msg, bool error = false) {
        status_ = msg;
        statusError_ = error;
        logLine((error ? "ERROR: " : "status: ") + msg);
    }

    // Error with details: the status line gets the first line, the log file everything.
    void setError(const std::string& what, const std::string& details = std::string()) {
        const std::string head = firstLine(details.empty() ? what : what + ": " + details);
        status_ = head + "  (details: " + kLogFileName + ")";
        statusError_ = true;
        logLine("ERROR: " + (details.empty() ? what : what + ": " + details));
    }

    void setupFont() {
        ImGuiIO& io = ImGui::GetIO();
        ImFont* font = nullptr;
#ifdef _WIN32
        wchar_t win[MAX_PATH] = {0};
        if (GetWindowsDirectoryW(win, MAX_PATH) > 0) {
            const std::string path = joinPath(wideToUtf8(win), "Fonts\\segoeui.ttf");
            std::error_code ec;
            if (fs::exists(toPath(path), ec)) font = io.Fonts->AddFontFromFileTTF(path.c_str(), 17.0f * dpiScale_);
        }
#endif
        if (!font) {
            ImFontConfig cfg;
            cfg.SizePixels = 15.0f * dpiScale_;
            io.Fonts->AddFontDefault(&cfg);
        }
    }

    // ---- video loading ----
    void beginOpen(const std::string& path) {
        flowDirty_ = false;
        opening_ = true;
        openingPath_ = path;
        PreviewRequest r;
        r.openPath = path;
        r.timeMs = 0;
        r.sensitivity = params_.sensitivity;
        r.overlay = params_.overlay;
        r.fine = params_.fine;
        openRequestId_ = previewPostedId_ = previewWorker_->post(std::move(r));
        setStatus("Opening " + fileNameOf(path) + "...");
    }

    void finishOpen(PreviewResult& res) {
        opening_ = false;
        if (!res.ok) {
            setError("Could not read this video (" + fileNameOf(openingPath_) + ")", res.error);
            return;
        }
        info_ = res.info;
        videoPath_ = openingPath_;
        hasVideo_ = true;
        timeMs_ = 0;
        liveValid_ = false;
        lastDir_ = dirOf(videoPath_);
        std::string msg = strf("Loaded %s: %dx%d, %.2f fps, %lld frames, %s", fileNameOf(videoPath_).c_str(),
                               info_.width, info_.height, info_.fps, static_cast<long long>(info_.frameCount),
                               formatTime(info_.durationMs).c_str());
        if (info_.rotationDegrees != 0) msg += strf(", rotated %d degrees", info_.rotationDegrees);
        setStatus(msg);
        applyPreview(res);
    }

    // ---- preview ----
    void markFlowDirty() {
        flowDirty_ = true;
        lastFlowChange_ = glfwGetTime();
    }

    void maybePostPreview() {
        if (!flowDirty_ || opening_ || exporting_ || !hasVideo_) return;
        const double now = glfwGetTime();
        const bool rested = now - lastFlowChange_ >= kFlowDebounceSeconds;   // the user stopped dragging
        const bool dueWhileDragging = now - lastPostTime_ >= kFlowThrottleSeconds;
        if (!rested && !dueWhileDragging) return;
        flowDirty_ = false;
        lastPostTime_ = now;
        PreviewRequest r;
        r.timeMs = timeMs_;
        r.sensitivity = params_.sensitivity;
        r.overlay = params_.overlay;
        r.fine = params_.fine;
        previewPostedId_ = previewWorker_->post(std::move(r));
    }

    void pollPreview() {
        uint64_t id = 0;
        PreviewResult res;
        if (!previewWorker_->tryTake(id, res)) return;
        if (opening_ && id == openRequestId_) {
            finishOpen(res);
            return;
        }
        if (id != previewPostedId_) return;   // stale: a newer request is on its way
        if (!res.ok) {
            setError("Preview failed", res.error);
            return;
        }
        applyPreview(res);
    }

    // Uploads the frame and the motion vectors to the GPU and draws the blur.
    void applyPreview(PreviewResult& res) {
        if (!res.ok || !res.frame) return;
        const int w = res.frame->width;
        const int h = res.frame->height;
        std::string err;
        if (!renderer_.isInitialized() || renderer_.width() != w || renderer_.height() != h) {
            hasPreview_ = false;
            if (!renderer_.init(w, h, &err)) {
                setError("Cannot create the preview renderer", err);
                return;
            }
        }
        if (!renderer_.uploadFrame(res.frame->rgba.data(), &err) ||
            !renderer_.uploadVectors(res.vectors.data(), &err)) {
            setError("Cannot upload the preview", err);
            return;
        }
        hasPreview_ = true;
        renderPreview();
    }

    // Blur Amount / Samples changed: draw again with the cached frame and flow (no new optical flow).
    void renderPreview() {
        if (!hasPreview_) return;
        std::string err;
        if (!renderer_.render(params_.blur, params_.samples, &err)) setError("Cannot draw the preview", err);
    }

    // ---- export ----
    static bool sameFile(const std::string& a, const std::string& b) {
        std::error_code ec;
        if (fs::equivalent(toPath(a), toPath(b), ec) && !ec) return true;
        std::string la = toPath(a).lexically_normal().u8string(), lb = toPath(b).lexically_normal().u8string();
        for (char& c : la) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (char& c : lb) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return la == lb;
    }

    void startExport(const std::string& outPath) {
        if (sameFile(outPath, videoPath_)) {
            setError("Choose a different file name", "the output must not overwrite the source video");
            return;
        }
        // The export thread needs its own OpenGL context; windows can only be created on this thread.
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        exportCtx_ = glfwCreateWindow(64, 64, "OpenVectorBlur export", nullptr, nullptr);
        if (!exportCtx_) {
            setError("Cannot start the export", "the second OpenGL context could not be created");
            return;
        }

        previewWorker_->cancelPending();
        flowDirty_ = false;
        exportShared_.reset(new ExportShared());
        exportOut_ = outPath;
        exporting_ = true;
        closeRequested_ = false;
        liveValid_ = false;
        lastLiveVersion_ = 0;
        setStatus("Exporting to " + outPath);

        ExportShared* shared = exportShared_.get();
        GLFWwindow* ctx = exportCtx_;
        const std::string in = videoPath_;
        const Params p = params_;
        const bool started = job_.start(
            [ctx, in, outPath, p, shared](const std::atomic<bool>& cancel) {
                runExportJob(ctx, in, outPath, p, *shared, cancel);
            },
            [] { wakeUi(); });
        if (!started) {   // cannot happen: a finished job is always joined first
            glfwDestroyWindow(exportCtx_);
            exportCtx_ = nullptr;
            exporting_ = false;
            setError("Cannot start the export", "the previous export has not finished");
        }
    }

    void pollExport() {
        if (!exporting_ || !exportShared_) return;
        {   // newest live frame
            std::lock_guard<std::mutex> lock(exportShared_->m);
            if (exportShared_->liveVersion != lastLiveVersion_ && !exportShared_->liveRgba.empty()) {
                lastLiveVersion_ = exportShared_->liveVersion;
                liveCopy_ = exportShared_->liveRgba;
                liveW_ = exportShared_->liveW;
                liveH_ = exportShared_->liveH;
                liveFresh_ = true;
            }
        }
        if (liveFresh_) {
            liveFresh_ = false;
            liveTex_.upload(liveCopy_.data(), liveW_, liveH_);
            liveValid_ = true;
        }
        if (job_.joinIfFinished()) finishExport();
    }

    void finishExport() {
        ovb::ExportResult r;
        {
            std::lock_guard<std::mutex> lock(exportShared_->m);
            r = exportShared_->result;
        }
        if (exportCtx_) {   // the job thread has released it; windows must be destroyed on this thread
            glfwDestroyWindow(exportCtx_);
            exportCtx_ = nullptr;
        }
        exporting_ = false;
        liveValid_ = false;
        exportShared_.reset();

        if (r.ok) {
            std::string msg = strf("Saved %s - %lld frames, encoder %s (%s)", exportOut_.c_str(),
                                   static_cast<long long>(r.framesWritten), r.encoder.c_str(),
                                   r.hardwareEncoder ? "hardware" : "software");
            if (r.audioCopied) msg += ", audio copied";
            else if (!r.audioNote.empty()) msg += ". Note: " + r.audioNote;
            setStatus(msg);
        } else if (r.cancelled) {
            setStatus("Export cancelled. The partial file was removed.");
        } else {
            setError("Export failed", r.error.empty() ? std::string("unknown error") : r.error);
        }
        if (closeRequested_) glfwSetWindowShouldClose(window_, GLFW_TRUE);
    }

    // ---- file dialogs (blocking, native) ----
    void releaseMouseAfterDialog() {
        // The button release happened inside the dialog: tell ImGui, or it would keep "dragging".
        ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    }

    void runPendingDialogs() {
        if (wantOpenDialog_) {
            wantOpenDialog_ = false;
            static const char* const kPatterns[] = {"*.mp4", "*.m4v", "*.mov", "*.mkv", "*.webm", "*.avi", "*.wmv",
                                                    "*.mpg", "*.mpeg", "*.ts",  "*.mts", "*.m2ts", "*.3gp", "*.flv"};
            const char* chosen = tinyfd_openFileDialog("Select a video", lastDir_.empty() ? nullptr : lastDir_.c_str(),
                                                       static_cast<int>(sizeof kPatterns / sizeof kPatterns[0]),
                                                       kPatterns, "Video files", 0);
            releaseMouseAfterDialog();
            if (chosen && chosen[0]) beginOpen(chosen);
        }
        if (wantExportDialog_) {
            wantExportDialog_ = false;
            // Like Android: OpenVectorBlur_<date>_<time>.mp4, here in the folder of the source video.
            const std::string def = joinPath(dirOf(videoPath_), "OpenVectorBlur_" + fileStamp() + ".mp4");
            static const char* const kPattern[] = {"*.mp4"};
            const char* chosen = tinyfd_saveFileDialog("Save the blurred video", def.c_str(), 1, kPattern, "MP4 video");
            releaseMouseAfterDialog();
            if (chosen && chosen[0]) {
                std::string out = chosen;
                if (!endsWithNoCase(out, ".mp4")) out += ".mp4";
                startExport(out);
            }
        }
    }

    // ---- UI ----
    static constexpr const char* kOverlayHint =
        "Keeps blurring moving things around and behind static banners, text and translucent GUI. "
        "Opaque overlays stay sharp; translucent ones get partial blur.";
    static constexpr const char* kFineHint =
        "Blurs small, fast, low-contrast detail such as asphalt, grass or gravel "
        "(for example in racing footage). Slower preview and export.";

    void drawUi() {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const ImGuiStyle& st = ImGui::GetStyle();
        const float statusH = ImGui::GetFrameHeight() + st.WindowPadding.y * 2.0f;
        const float panelW = std::min(std::max(vp->WorkSize.x * 0.30f, 340.0f * dpiScale_), 460.0f * dpiScale_);
        const float bodyH = vp->WorkSize.y - statusH;
        const ImGuiWindowFlags fixed = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                       ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                                       ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x - panelW, bodyH));
        ImGui::Begin("##preview", nullptr, fixed | ImGuiWindowFlags_NoScrollbar);
        drawPreviewWindow();
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - panelW, vp->WorkPos.y));
        ImGui::SetNextWindowSize(ImVec2(panelW, bodyH));
        ImGui::Begin("##controls", nullptr, fixed);
        drawControlsWindow();
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x, vp->WorkPos.y + bodyH));
        ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, statusH));
        ImGui::Begin("##status", nullptr, fixed | ImGuiWindowFlags_NoScrollbar);
        if (statusError_) ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.40f, 1.0f), "%s", status_.c_str());
        else ImGui::TextUnformatted(status_.c_str());
        if (ImGui::IsItemHovered() && !status_.empty()) ImGui::SetTooltip("%s", status_.c_str());
        ImGui::End();
    }

    void drawPreviewWindow() {
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float rowH = ImGui::GetFrameHeightWithSpacing();
        const float timelineH = rowH * 2.0f;
        const ImVec2 area(avail.x, std::max(40.0f, avail.y - timelineH));

        const bool showLive = exporting_ && liveValid_ && liveTex_.id() != 0;
        const bool showPreview = !showLive && hasVideo_ && hasPreview_ && renderer_.isInitialized();
        if (showLive) {
            drawFrameImage(liveTex_.id(), liveTex_.width(), liveTex_.height(), info_.rotationDegrees, origin, area);
        } else if (showPreview) {
            drawFrameImage(renderer_.resultTexture(), renderer_.width(), renderer_.height(), info_.rotationDegrees,
                           origin, area);
        } else {
            const char* msg = opening_ ? "Opening..." : "Select a video to preview the motion blur";
            const ImVec2 ts = ImGui::CalcTextSize(msg);
            ImGui::SetCursorScreenPos(ImVec2(origin.x + (area.x - ts.x) * 0.5f, origin.y + (area.y - ts.y) * 0.5f));
            ImGui::TextDisabled("%s", msg);
        }
        if (hasVideo_ && !exporting_ && (flowDirty_ || (previewWorker_ && previewWorker_->busy()))) {
            ImGui::SetCursorScreenPos(ImVec2(origin.x + 8.0f * dpiScale_, origin.y + 6.0f * dpiScale_));
            ImGui::TextDisabled("Updating preview...");
        }

        // Timeline (milliseconds), label exactly like Android: "Timeline: m:ss.mmm / m:ss.mmm".
        ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + area.y + ImGui::GetStyle().ItemSpacing.y));
        ImGui::BeginDisabled(!hasVideo_ || opening_ || exporting_);
        const int maxMs = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(INT_MAX, info_.durationMs)));
        ImGui::Text("Timeline: %s / %s", formatTime(timeMs_).c_str(), formatTime(info_.durationMs).c_str());
        ImGui::SetNextItemWidth(-1.0f);
        int t = timeMs_;
        if (ImGui::SliderInt("##timeline", &t, 0, maxMs, "")) {
            timeMs_ = t;
            markFlowDirty();
        }
        ImGui::EndDisabled();
    }

    void drawControlsWindow() {
        const bool busyUi = opening_ || exporting_;

        ImGui::TextUnformatted("OpenVectorBlur (Per-Pixel RSMB)");
        ImGui::TextDisabled("Version %s", OVB_VERSION);
        ImGui::Spacing();

        ImGui::BeginDisabled(busyUi);
        if (ImGui::Button("Select Video", ImVec2(-1.0f, 0.0f))) wantOpenDialog_ = true;
        ImGui::EndDisabled();
        ImGui::BeginDisabled(busyUi || !hasVideo_);
        if (ImGui::Button("Export RSMB Video", ImVec2(-1.0f, 0.0f))) wantExportDialog_ = true;
        ImGui::EndDisabled();
        if (ImGui::Button("Credits", ImVec2(-1.0f, 0.0f))) ImGui::OpenPopup("Credits");
        drawCreditsPopup();

        ImGui::Separator();
        ImGui::BeginDisabled(!hasVideo_ || busyUi);

        ImGui::Text("Blur Amount: %.2f", params_.blur);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::SliderFloat("##blur", &params_.blur, 0.0f, 1.5f, "")) renderPreview();

        ImGui::Text("Sensitivity: %.2f", params_.sensitivity);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::SliderFloat("##sensitivity", &params_.sensitivity, 0.0f, 1.0f, "")) markFlowDirty();

        ImGui::Text("Samples: %d", params_.samples);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::SliderInt("##samples", &params_.samples, 8, 32, "")) renderPreview();

        ImGui::Spacing();
        if (ImGui::Checkbox("Overlay tracking", &params_.overlay)) markFlowDirty();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", kOverlayHint);
        ImGui::PopTextWrapPos();

        ImGui::Spacing();
        if (ImGui::Checkbox("Fine detail", &params_.fine)) markFlowDirty();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", kFineHint);
        ImGui::PopTextWrapPos();
        ImGui::EndDisabled();

        ImGui::Separator();
        if (exporting_ && exportShared_) {
            const int64_t done = exportShared_->done.load();
            const int64_t total = exportShared_->total.load();
            std::string text;
            float fraction = 0.0f;
            if (total <= 0 && done == 0) {
                text = "Starting export...";
            } else if (total > 0 && done >= total) {
                text = strf("Finalizing (Frame %lld / %lld)", static_cast<long long>(done), static_cast<long long>(done));
                fraction = 0.99f;
            } else if (total > 0) {
                const int percent = static_cast<int>(std::min<int64_t>(99, done * 100 / total));
                text = strf("Frame %lld / %lld (%d%%)", static_cast<long long>(done), static_cast<long long>(total), percent);
                fraction = static_cast<float>(done) / static_cast<float>(total);
            } else {
                text = strf("Frame %lld", static_cast<long long>(done));
            }
            ImGui::ProgressBar(fraction, ImVec2(-FLT_MIN, 0.0f), text.c_str());
        } else {
            ImGui::Dummy(ImVec2(0.0f, ImGui::GetFrameHeight()));
        }
    }

    void drawCreditsPopup() {
        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (!ImGui::BeginPopupModal("Credits", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);

        ImGui::TextUnformatted("OpenVectorBlur");
        ImGui::TextDisabled("Per-pixel smart vector motion blur for Windows.");
        ImGui::Spacing();
        ImGui::TextUnformatted("Created by");
        ImGui::TextDisabled("Handukkan");
        ImGui::Spacing();
        ImGui::TextUnformatted("Libraries");
        ImGui::BulletText("Dear ImGui (MIT)");
        ImGui::BulletText("GLFW (zlib/libpng) and GLEW (modified BSD / MIT)");
        ImGui::BulletText("OpenCV (Apache 2.0)");
        ImGui::BulletText("FFmpeg (LGPL 2.1+ / GPL 2+)");
        ImGui::BulletText("x264 (GPL 2+)");
        ImGui::BulletText("tinyfiledialogs (zlib)");
        ImGui::Spacing();
        ImGui::TextUnformatted("License");
        ImGui::TextDisabled("The source code of OpenVectorBlur is released under the MIT license. This Windows "
                            "build includes the x264 encoder (GNU GPL v2 or later), so the program as distributed "
                            "is provided under the terms of the GPL. The source code is available at "
                            "github.com/Handukkan/Per-Pixel-Smart-Vector-Motion-Blur");
        ImGui::Spacing();
        ImGui::TextDisabled("Version %s", OVB_VERSION);
        ImGui::TextDisabled("Log file: %s", gLog.path().c_str());
        ImGui::PopTextWrapPos();

        ImGui::Spacing();
        if (ImGui::Button("Close", ImVec2(120.0f * dpiScale_, 0.0f))) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    // ---- members ----
    GLFWwindow* window_ = nullptr;
    GLFWwindow* exportCtx_ = nullptr;   // hidden window that carries the export thread's OpenGL context
    float dpiScale_ = 1.0f;

    Params params_;

    // video
    bool hasVideo_ = false;
    bool opening_ = false;
    std::string videoPath_;
    std::string openingPath_;
    std::string lastDir_;
    ovb::VideoInfo info_;
    int timeMs_ = 0;

    // preview
    PreviewBackend backend_;
    std::unique_ptr<PreviewWorker> previewWorker_;
    uint64_t previewPostedId_ = 0;
    uint64_t openRequestId_ = 0;
    ovb::BlurRenderer renderer_;   // preview renderer, lives in the main OpenGL context
    bool hasPreview_ = false;
    bool flowDirty_ = false;
    double lastFlowChange_ = 0.0;
    double lastPostTime_ = 0.0;

    // export
    ovb_gui::BackgroundJob job_;
    std::unique_ptr<ExportShared> exportShared_;
    bool exporting_ = false;
    bool closeRequested_ = false;
    std::string exportOut_;
    uint64_t lastLiveVersion_ = 0;
    std::vector<uint8_t> liveCopy_;
    int liveW_ = 0;
    int liveH_ = 0;
    bool liveFresh_ = false;
    bool liveValid_ = false;
    GlTexture liveTex_;

    // ui
    std::string status_;
    bool statusError_ = false;
    bool wantOpenDialog_ = false;
    bool wantExportDialog_ = false;
};

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool attached = attachParentConsole();   // also print to PowerShell / cmd when started from there

    // "OpenVectorBlur.exe --version": print the version and exit without opening a window.
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-v") == 0) {
            std::printf("OpenVectorBlur %s\n", OVB_VERSION);
            return 0;
        }
    }

    gLog.setConsole(attached);
    App app;
    int rc = 0;
    if (app.init()) {
        app.run();
    } else {
        rc = 1;
    }
    app.shutdown();
    return rc;
}
