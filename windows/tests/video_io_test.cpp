// video_io_test.cpp - checks core/video_io (FFmpeg) without any GUI or GPU.
//
// Usage:
//   video_io_test [--assets DIR] [--out DIR]
//       Self-test with the clips in tests/assets (searched in a few default places when
//       --assets is not given). Exports are written to --out (default ./video_io_test_out)
//       and are kept so they can be played and inspected.
//   video_io_test FILE [OUT.mp4]
//       Probes FILE and exports it unchanged (decode -> encode) to OUT.mp4; prints speed and
//       the encoder that was used. Use it with any video of yours.
//
// Exit codes: 0 all checks passed, 1 a check failed, 2 usage / missing files.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "video_io.h"

namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

std::string strf(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

std::mutex gLogMutex;

void logSink(const std::string& line) {
    std::lock_guard<std::mutex> lock(gLogMutex);
    std::printf("      | %s\n", line.c_str());
}

// Paths are handled as UTF-8 strings everywhere; std::filesystem needs u8path to read them that way.
fs::path toPath(const std::string& utf8) { return fs::u8path(utf8); }
std::string toUtf8(const fs::path& p) { return p.u8string(); }
bool fileExists(const std::string& utf8) {
    std::error_code ec;   // the non-throwing overload
    return fs::exists(toPath(utf8), ec);
}

double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double se = 0.0;
    size_t n = 0;
    for (size_t i = 0; i + 3 < a.size(); i += 4) {
        for (size_t c = 0; c < 3; ++c) {
            const double d = static_cast<double>(a[i + c]) - static_cast<double>(b[i + c]);
            se += d * d;
            ++n;
        }
    }
    if (se == 0.0) return 99.0;
    return 10.0 * std::log10(255.0 * 255.0 / (se / static_cast<double>(n)));
}

bool readPpm(const std::string& utf8Path, int& w, int& h, std::vector<uint8_t>& rgb) {
    std::ifstream f(toPath(utf8Path), std::ios::binary);
    if (!f) return false;
    std::string magic;
    int maxv = 0;
    f >> magic >> w >> h >> maxv;
    if (magic != "P6" || maxv != 255 || w <= 0 || h <= 0) return false;
    f.get();   // the single whitespace after the header
    rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return f.gcount() == static_cast<std::streamsize>(rgb.size());
}

double meanAbsDiffRgbaVsRgb(const ovb::Frame& f, const std::vector<uint8_t>& rgb) {
    const size_t n = static_cast<size_t>(f.width) * static_cast<size_t>(f.height);
    if (rgb.size() != n * 3u || f.rgba.size() != n * 4u) return 1e9;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i)
        for (size_t c = 0; c < 3; ++c)
            sum += std::abs(static_cast<int>(f.rgba[i * 4 + c]) - static_cast<int>(rgb[i * 3 + c]));
    return sum / static_cast<double>(n * 3u);
}

// Reads every frame of a file (full size) with the sequential API.
bool readAll(ovb::VideoSource& src, std::vector<ovb::Frame>& frames, std::string* err) {
    frames.clear();
    if (!src.rewind(err)) return false;
    for (;;) {
        ovb::Frame f;
        bool eof = false;
        if (!src.readNext(f, &eof, err)) return false;
        if (eof) break;
        frames.push_back(std::move(f));
    }
    return true;
}

// ---------------------------------------------------------------------------------------
// Frame processors
// ---------------------------------------------------------------------------------------

// Copies the current frame, and verifies that prev / curr / next are the right neighbours.
class PassThrough : public ovb::FrameProcessor {
public:
    explicit PassThrough(const std::vector<ovb::Frame>* reference) : ref_(reference) {}

    bool begin(const ovb::VideoInfo& info, std::string*) override {
        began = true;
        width = info.width;
        height = info.height;
        return true;
    }

    bool process(const ovb::Frame& prev, const ovb::Frame& curr, const ovb::Frame& next, uint8_t* out,
                 std::string*) override {
        const size_t i = index++;
        if (ref_ && i < ref_->size()) {
            const size_t n = ref_->size();
            const ovb::Frame& expectPrev = (*ref_)[i == 0 ? 0 : i - 1];
            const ovb::Frame& expectNext = (*ref_)[i + 1 < n ? i + 1 : n - 1];
            if (curr.ptsUs != (*ref_)[i].ptsUs || curr.rgba != (*ref_)[i].rgba) ++neighbourErrors;
            if (prev.ptsUs != expectPrev.ptsUs || prev.rgba != expectPrev.rgba) ++neighbourErrors;
            if (next.ptsUs != expectNext.ptsUs || next.rgba != expectNext.rgba) ++neighbourErrors;
        }
        if (curr.gray.size() != static_cast<size_t>(curr.width) * static_cast<size_t>(curr.height)) ++grayErrors;
        std::copy(curr.rgba.begin(), curr.rgba.end(), out);
        return true;
    }

    void end() override { ended = true; }

    bool began = false;
    bool ended = false;
    int width = 0;
    int height = 0;
    size_t index = 0;
    int neighbourErrors = 0;
    int grayErrors = 0;

private:
    const std::vector<ovb::Frame>* ref_;
};

// Fails (or requests a cancel) at a given frame.
class Saboteur : public ovb::FrameProcessor {
public:
    Saboteur(size_t atFrame, std::atomic<bool>* cancelFlag) : at_(atFrame), cancel_(cancelFlag) {}

    bool process(const ovb::Frame&, const ovb::Frame& curr, const ovb::Frame&, uint8_t* out,
                 std::string* err) override {
        if (index == at_) {
            if (cancel_) {
                cancel_->store(true);
            } else {
                *err = "boom";
                return false;
            }
        }
        ++index;
        std::copy(curr.rgba.begin(), curr.rgba.end(), out);
        return true;
    }
    void end() override { ended = true; }

    size_t index = 0;
    bool ended = false;

private:
    size_t at_;
    std::atomic<bool>* cancel_;
};

// ---------------------------------------------------------------------------------------
// One clip
// ---------------------------------------------------------------------------------------

struct Clip {
    const char* file;
    int frames;
    int rotation;
    bool hasAudio;
    const char* audioCodec;
    int audioPackets;
    bool audioCopied;         // expected: is the audio copied into the MP4 (false: dropped with a note)
    bool vfr;                 // variable frame rate: the frame spacing must not be uniform
    bool colorRef;            // compare frame 0 with ref_f0.ppm (checks matrix / range handling)
};

const Clip kClips[] = {
    {"plain_601.mp4", 45, 0, false, "", 0, false, false, true},
    {"tagged_709.mp4", 45, 0, false, "", 0, false, false, true},
    {"fullrange_709.mp4", 45, 0, false, "", 0, false, false, true},
    {"audio_aac.mp4", 45, 0, true, "aac", 66, true, false, false},
    {"rot90_audio.mp4", 45, 90, true, "aac", 66, true, false, false},
    {"vfr_audio.mp4", 38, 0, true, "aac", 66, true, true, false},
    {"mkv_vorbis.mkv", 45, 0, true, "vorbis", 67, false, false, false},
    {"hevc.mp4", 45, 0, false, "", 0, false, false, false},
};

void testProbeAndDecode(const std::string& in, const Clip& c, const std::string& assets,
                        std::vector<ovb::Frame>& frames) {
    ovb::VideoSource src;
    std::string err;
    bool ok = src.open(in, &err, true);
    check(ok, ok ? "open" : "open failed: " + err);
    if (!ok) return;
    const ovb::VideoInfo vi = src.info();

    check(vi.width == 192 && vi.height == 108, strf("size %dx%d (expect 192x108)", vi.width, vi.height));
    check(vi.frameCount == c.frames, strf("frame count %lld (expect %d)", static_cast<long long>(vi.frameCount), c.frames));
    check(vi.rotationDegrees == c.rotation, strf("rotation %d (expect %d)", vi.rotationDegrees, c.rotation));
    check(vi.fps > 20.0 && vi.fps < 35.0, strf("fps %.3f", vi.fps));
    check(vi.durationMs > 1300 && vi.durationMs < 1700, strf("duration %lld ms", static_cast<long long>(vi.durationMs)));
    check(vi.hasAudio == c.hasAudio, strf("audio present: %s", vi.hasAudio ? "yes" : "no"));
    if (c.hasAudio && vi.hasAudio) {
        check(vi.audioCodec == c.audioCodec, "audio codec '" + vi.audioCodec + "' (expect '" + c.audioCodec + "')");
        check(vi.audioPackets == c.audioPackets,
              strf("audio packets %lld (expect %d)", static_cast<long long>(vi.audioPackets), c.audioPackets));
    }

    // ---- sequential decode ----
    ok = readAll(src, frames, &err);
    check(ok, ok ? "sequential decode" : "sequential decode failed: " + err);
    if (!ok) return;
    check(static_cast<int>(frames.size()) == c.frames,
          strf("decoded %zu frames (expect %d)", frames.size(), c.frames));
    bool increasing = true, alphaOk = true, grayOk = true;
    int64_t minGap = INT64_MAX, maxGap = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
        const ovb::Frame& f = frames[i];
        if (i > 0) {
            const int64_t gap = f.ptsUs - frames[i - 1].ptsUs;
            if (gap <= 0) increasing = false;
            minGap = std::min(minGap, gap);
            maxGap = std::max(maxGap, gap);
        }
        for (size_t p = 3; p < f.rgba.size(); p += 4)
            if (f.rgba[p] != 255) {
                alphaOk = false;
                break;
            }
        if (f.gray.size() != static_cast<size_t>(f.width) * static_cast<size_t>(f.height)) {
            grayOk = false;
        } else {
            for (size_t k = 0; k < f.gray.size(); k += 97) {
                const uint8_t* px = &f.rgba[k * 4];
                if (f.gray[k] != static_cast<uint8_t>((77 * px[0] + 150 * px[1] + 29 * px[2]) >> 8)) grayOk = false;
            }
        }
    }
    check(increasing, "frame timestamps strictly increase");
    check(alphaOk, "alpha is 255 in every pixel");
    check(grayOk, "gray = (77R + 150G + 29B) >> 8");
    if (c.vfr) {
        check(maxGap > minGap * 3 / 2,
              strf("clip really is variable frame rate (gaps %lld..%lld us)", static_cast<long long>(minGap),
                   static_cast<long long>(maxGap)));
    }

    // ---- colour handling against the exact RGB reference ----
    if (c.colorRef) {
        int rw = 0, rh = 0;
        std::vector<uint8_t> rgb;
        if (!readPpm(assets + "/ref_f0.ppm", rw, rh, rgb) || rw != frames[0].width || rh != frames[0].height) {
            check(false, "reference frame ref_f0.ppm could not be read");
        } else {
            const double d = meanAbsDiffRgbaVsRgb(frames[0], rgb);
            // Correct matrix + range: 0.6 .. 1.6 levels. A wrong matrix gives ~7, a wrong range ~14.
            check(d <= 3.0, strf("frame 0 matches the source RGB (mean |diff| %.2f levels, limit 3.0)", d));
        }
    }

    // ---- random access (the live-preview path) ----
    const size_t n = frames.size();
    ovb::FrameWindow w;
    ok = src.decodeWindowAt(0, 0, w, &err);
    check(ok, ok ? "decodeWindowAt(0)" : "decodeWindowAt(0) failed: " + err);
    if (ok) {
        check(w.prev == w.curr && w.next != w.curr, "first frame: prev aliases curr, next is a real frame");
        check(w.curr->rgba == frames[0].rgba && w.next->rgba == frames[1].rgba,
              "first window equals the sequentially decoded frames 0 and 1");
    }

    const int64_t tMid = src.info().durationMs / 2;
    ok = src.decodeWindowAt(tMid, 0, w, &err);
    check(ok, ok ? "decodeWindowAt(middle)" : "decodeWindowAt(middle) failed: " + err);
    if (ok) {
        // Expected shown frame: the last one with pts <= tMid.
        size_t k = 0;
        for (size_t i = 0; i < n; ++i)
            if (frames[i].ptsUs <= tMid * 1000) k = i;
        const bool shape = k > 0 && k + 1 < n;
        check(shape, "middle of the clip is not at an edge");
        if (shape) {
            check(w.curr->ptsUs == frames[k].ptsUs && w.curr->rgba == frames[k].rgba,
                  strf("middle window shows frame %zu exactly (frame-accurate seek)", k));
            check(w.prev->rgba == frames[k - 1].rgba && w.next->rgba == frames[k + 1].rgba,
                  "previous and next frames are the true neighbours");
        }
        ovb::FrameWindow again;
        const bool ok2 = src.decodeWindowAt(tMid, 0, again, &err);
        check(ok2 && again.curr == w.curr, "asking for the same time again returns the cached window");
    }

    ok = src.decodeWindowAt(src.info().durationMs + 5000, 0, w, &err);
    check(ok, ok ? "decodeWindowAt(past the end)" : "decodeWindowAt(past the end) failed: " + err);
    if (ok) {
        check(w.next == w.curr, "last frame: next aliases curr");
        check(w.curr->rgba == frames[n - 1].rgba, "past the end shows the last frame");
    }

    ok = src.decodeWindowAt(tMid, 96, w, &err);
    check(ok && w.curr->width == 96 && w.curr->height == 54,
          ok ? strf("preview size cap: %dx%d (expect 96x54)", w.curr->width, w.curr->height)
             : "decodeWindowAt with size cap failed: " + err);
}

void testExportRoundTrip(const std::string& in, const std::string& outDir, const Clip& c,
                         const std::vector<ovb::Frame>& inFrames, const std::string& encoderToForce) {
    ovb::VideoSource inSrc;
    std::string err;
    if (!inSrc.open(in, &err, true)) {
        check(false, "reopen input: " + err);
        return;
    }
    const ovb::VideoInfo iv = inSrc.info();

    std::string stem = fs::path(toPath(in)).stem().u8string();
    const std::string outPath = outDir + "/" + stem + (encoderToForce.empty() ? "_auto" : "_" + encoderToForce) + ".mp4";

    PassThrough proc(&inFrames);
    ovb::ExportOptions opt;
    if (!encoderToForce.empty()) opt.forceEncoder = encoderToForce;
    std::atomic<bool> cancel{false};
    int64_t progressCalls = 0, lastDone = 0, lastTotal = 0;
    auto progress = [&](int64_t done, int64_t total) {
        ++progressCalls;
        lastDone = done;
        lastTotal = total;
    };

    const auto t0 = Clock::now();
    const ovb::ExportResult res = ovb::exportVideo(in, outPath, proc, opt, progress, &cancel);
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();

    check(res.ok, res.ok ? strf("export ok in %.2f s with %s (%s)", secs, res.encoder.c_str(),
                                res.hardwareEncoder ? "hardware" : "software")
                         : "export failed: " + res.error);
    if (!res.ok) return;
    check(proc.began && proc.ended, "processor begin() / end() were both called");
    check(proc.neighbourErrors == 0, strf("processor received the right prev / curr / next every time (%d errors)", proc.neighbourErrors));
    check(proc.grayErrors == 0, "processor received gray frames");
    check(res.framesWritten == c.frames, strf("frames written %lld (expect %d)", static_cast<long long>(res.framesWritten), c.frames));
    check(progressCalls == c.frames && lastDone == c.frames && lastTotal == c.frames,
          strf("progress reported %lld times, last %lld / %lld", static_cast<long long>(progressCalls),
               static_cast<long long>(lastDone), static_cast<long long>(lastTotal)));

    // ---- inspect the output ----
    ovb::VideoSource outSrc;
    bool ok = outSrc.open(outPath, &err, true);
    check(ok, ok ? "output file opens" : "output does not open: " + err);
    if (!ok) return;
    const ovb::VideoInfo ov = outSrc.info();
    check(ov.container.find("mp4") != std::string::npos, "output container: " + ov.container);
    check(ov.videoCodec == "h264", "output video codec: " + ov.videoCodec);
    check(ov.width == iv.width && ov.height == iv.height, strf("output size %dx%d", ov.width, ov.height));
    check(ov.frameCount == iv.frameCount, strf("output frame count %lld (input %lld)", static_cast<long long>(ov.frameCount),
                                               static_cast<long long>(iv.frameCount)));
    check(ov.rotationDegrees == iv.rotationDegrees,
          strf("rotation preserved: %d (input %d)", ov.rotationDegrees, iv.rotationDegrees));
    check(std::llabs(ov.durationMs - iv.durationMs) <= 100,
          strf("duration %lld ms (input %lld ms)", static_cast<long long>(ov.durationMs), static_cast<long long>(iv.durationMs)));

    // audio
    if (iv.hasAudio) {
        check(res.audioCopied == c.audioCopied,
              strf("audio copied: %d (expected %d)", res.audioCopied ? 1 : 0, c.audioCopied ? 1 : 0));
        check(res.audioCopied == ov.hasAudio,
              strf("result.audioCopied (%d) agrees with the file (%d)", res.audioCopied ? 1 : 0, ov.hasAudio ? 1 : 0));
        if (c.audioCopied && ov.hasAudio) {
            check(ov.audioCodec == iv.audioCodec, "audio codec unchanged: " + ov.audioCodec);
            check(ov.audioPackets == iv.audioPackets,
                  strf("audio packets %lld (input %lld): stream copy", static_cast<long long>(ov.audioPackets),
                       static_cast<long long>(iv.audioPackets)));
            const int64_t offIn = iv.firstVideoPtsUs - iv.firstAudioPtsUs;
            const int64_t offOut = ov.firstVideoPtsUs - ov.firstAudioPtsUs;
            check(std::llabs(offIn - offOut) <= 50000,
                  strf("audio / video offset preserved (%lld us -> %lld us)", static_cast<long long>(offIn),
                       static_cast<long long>(offOut)));
        }
        if (!c.audioCopied) {
            check(!ov.hasAudio && !res.audioNote.empty(), "audio dropped with an explanation: " + res.audioNote);
        }
    } else {
        check(!ov.hasAudio, "no audio invented");
    }

    // frames and timing of the output
    std::vector<ovb::Frame> outFrames;
    ok = readAll(outSrc, outFrames, &err);
    check(ok && outFrames.size() == inFrames.size(),
          ok ? strf("output decodes to %zu frames", outFrames.size()) : "output decode failed: " + err);
    if (!ok || outFrames.size() != inFrames.size()) return;

    int64_t worstInterval = 0;
    double minPsnr = 99.0;
    int orderViolations = 0;
    for (size_t i = 0; i < inFrames.size(); ++i) {
        const int64_t di = (outFrames[i].ptsUs - outFrames[0].ptsUs) - (inFrames[i].ptsUs - inFrames[0].ptsUs);
        worstInterval = std::max<int64_t>(worstInterval, std::llabs(di));
        const double p = psnr(inFrames[i].rgba, outFrames[i].rgba);
        minPsnr = std::min(minPsnr, p);
        if (i > 0 && i + 1 < inFrames.size()) {
            const double pPrev = psnr(inFrames[i].rgba, outFrames[i - 1].rgba);
            const double pNext = psnr(inFrames[i].rgba, outFrames[i + 1].rgba);
            if (!(p > pPrev && p > pNext)) ++orderViolations;
        }
    }
    check(worstInterval <= 1000, strf("every frame keeps its timestamp (worst deviation %lld us, VFR spacing preserved)", static_cast<long long>(worstInterval)));
    check(std::llabs(outFrames[0].ptsUs - inFrames[0].ptsUs) <= 5000,
          strf("first frame time preserved (%lld us -> %lld us)", static_cast<long long>(inFrames[0].ptsUs), static_cast<long long>(outFrames[0].ptsUs)));
    check(minPsnr >= 28.0, strf("re-encoded frames resemble the input (worst PSNR %.1f dB, limit 28)", minPsnr));
    check(orderViolations == 0, strf("frame order intact: each output frame is closest to its own input (%d violations)", orderViolations));
}

// ---------------------------------------------------------------------------------------
// Error handling, cancel, failures
// ---------------------------------------------------------------------------------------

void testErrorPaths(const std::string& assets, const std::string& outDir) {
    std::printf("error handling\n");
    std::string err;

    {
        ovb::VideoSource s;
        const bool ok = s.open(assets + "/this_file_does_not_exist.mp4", &err);
        check(!ok && !err.empty(), "missing file is reported: " + err);
    }
    {
        const std::string junk = outDir + "/not_a_video.txt";
        {
            std::ofstream f(toPath(junk), std::ios::binary);
            f << "This is plain text, not a video.\n";
        }
        ovb::VideoSource s;
        const bool ok = s.open(junk, &err);
        check(!ok && !err.empty(), "a text file is rejected: " + err);
    }
    {
        ovb::VideoSource s;
        const bool ok = s.open(assets + "/audio_only.m4a", &err);
        check(!ok && err.find("no video stream") != std::string::npos, "audio-only file: " + err);
    }

    const std::string in = assets + "/audio_aac.mp4";
    {
        PassThrough proc(nullptr);
        ovb::ExportOptions opt;
        opt.forceEncoder = "no_such_encoder";
        const std::string out = outDir + "/should_not_exist.mp4";
        const ovb::ExportResult r = ovb::exportVideo(in, out, proc, opt);
        check(!r.ok && !r.cancelled && !r.error.empty(), "unknown encoder: " + r.error);
        check(!fileExists(out), "no output file is left behind after an encoder failure");
        check(proc.began && proc.ended, "processor.end() is still called after a failure");
    }
    {
        PassThrough proc(nullptr);
        const ovb::ExportResult r = ovb::exportVideo(in, in, proc);
        check(!r.ok && !r.error.empty(), "output = input is refused: " + r.error);
    }
    {
        PassThrough proc(nullptr);
        const ovb::ExportResult r = ovb::exportVideo(in, outDir + "/no_such_folder/x.mp4", proc);
        check(!r.ok && !r.error.empty(), "unwritable output path is reported: " + r.error);
    }
    {
        Saboteur proc(3, nullptr);
        const std::string out = outDir + "/failed_midway.mp4";
        const ovb::ExportResult r = ovb::exportVideo(in, out, proc);
        check(!r.ok && !r.cancelled && r.error == "boom", "processor error stops the export with its message");
        check(!fileExists(out), "partial output is deleted after a processor failure");
        check(proc.ended, "processor.end() is called after a processor failure");
    }
    {
        std::atomic<bool> cancel{false};
        Saboteur proc(5, &cancel);
        const std::string out = outDir + "/cancelled.mp4";
        const ovb::ExportResult r = ovb::exportVideo(in, out, proc, ovb::ExportOptions(), ovb::ProgressFn(), &cancel);
        check(!r.ok && r.cancelled, "cancel request stops the export (cancelled = true)");
        check(!fileExists(out), "partial output is deleted after a cancel");
        check(proc.index <= 7, strf("it stopped promptly (%zu frames processed)", proc.index));
    }
}

// ---------------------------------------------------------------------------------------
// Command line: any file
// ---------------------------------------------------------------------------------------

int probeAndExport(const std::string& in, std::string out) {
    if (out.empty()) out = in + ".out.mp4";
    ovb::VideoSource src;
    std::string err;
    if (!src.open(in, &err, true)) {
        std::printf("Cannot open: %s\n", err.c_str());
        return 1;
    }
    const ovb::VideoInfo v = src.info();
    std::printf("input   : %s\n", in.c_str());
    std::printf("video   : %s %dx%d %s, %.3f fps, %lld frames, %lld ms, rotation %d, %lld kbit/s\n", v.videoCodec.c_str(),
                v.width, v.height, v.pixelFormat.c_str(), v.fps, static_cast<long long>(v.frameCount),
                static_cast<long long>(v.durationMs), v.rotationDegrees, static_cast<long long>(v.bitRate / 1000));
    std::printf("colour  : %s\n", v.colorInfo.c_str());
    if (v.hasAudio) std::printf("audio   : %s, %d Hz, %d ch, %lld packets\n", v.audioCodec.c_str(), v.audioSampleRate, v.audioChannels, static_cast<long long>(v.audioPackets));
    else std::printf("audio   : none\n");

    PassThrough proc(nullptr);
    int64_t lastPrinted = -1;
    auto progress = [&](int64_t done, int64_t total) {
        if (done == total || done - lastPrinted >= 30) {
            std::printf("\r  %lld / %lld frames", static_cast<long long>(done), static_cast<long long>(total));
            std::fflush(stdout);
            lastPrinted = done;
        }
    };
    const auto t0 = Clock::now();
    const ovb::ExportResult r = ovb::exportVideo(in, out, proc, ovb::ExportOptions(), progress);
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    std::printf("\n");
    if (!r.ok) {
        std::printf("EXPORT FAILED: %s\n", r.error.c_str());
        return 1;
    }
    std::printf("output  : %s\n", out.c_str());
    std::printf("encoder : %s (%s)\n", r.encoder.c_str(), r.hardwareEncoder ? "hardware" : "software");
    std::printf("audio   : %s\n", r.audioCopied ? "copied" : (r.audioNote.empty() ? "none" : r.audioNote.c_str()));
    std::printf("speed   : %lld frames in %.1f s = %.1f fps\n", static_cast<long long>(r.framesWritten), secs,
                secs > 0 ? static_cast<double>(r.framesWritten) / secs : 0.0);
    return 0;
}

std::string findAssets(const std::string& given) {
    std::vector<std::string> candidates;
    if (!given.empty()) candidates.push_back(given);
    candidates.push_back("assets");
    candidates.push_back("tests/assets");
    candidates.push_back("windows/tests/assets");
    candidates.push_back("../tests/assets");
    candidates.push_back("../../windows/tests/assets");
    candidates.push_back("../../../windows/tests/assets");
    for (const std::string& c : candidates)
        if (fileExists(c + "/plain_601.mp4")) return c;
    return std::string();
}

}  // namespace

int main(int argc, char** argv) {
    std::string assets, outDir = "video_io_test_out";
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--assets" && i + 1 < argc) assets = argv[++i];
        else if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else if (a == "-h" || a == "--help") {
            std::printf("usage: video_io_test [--assets DIR] [--out DIR]\n       video_io_test FILE [OUT.mp4]\n");
            return 0;
        } else positional.push_back(a);
    }

    std::setvbuf(stdout, nullptr, _IONBF, 0);   // unbuffered: nothing is lost if the program crashes
    ovb::setVideoLogSink(logSink);

    if (!positional.empty()) return probeAndExport(positional[0], positional.size() > 1 ? positional[1] : std::string());

    const std::string dir = findAssets(assets);
    if (dir.empty()) {
        std::fprintf(stderr, "error: test clips not found. Run from the repository root or pass --assets DIR\n"
                             "(the clips are in windows/tests/assets).\n");
        return 2;
    }
    std::error_code ec;
    fs::create_directories(toPath(outDir), ec);
    if (ec) {
        std::fprintf(stderr, "error: cannot create the output folder '%s'\n", outDir.c_str());
        return 2;
    }
    std::printf("video_io self-test: clips in '%s', outputs in '%s'\n", dir.c_str(), outDir.c_str());

    for (const Clip& c : kClips) {
        std::printf("clip %s\n", c.file);
        const std::string in = dir + "/" + c.file;
        std::vector<ovb::Frame> frames;
        testProbeAndDecode(in, c, dir, frames);
        if (frames.empty()) continue;
        std::printf("  export (automatic encoder choice)\n");
        testExportRoundTrip(in, outDir, c, frames, std::string());
        std::printf("  export (forced software encoder libx264)\n");
        testExportRoundTrip(in, outDir, c, frames, "libx264");
    }
    testErrorPaths(dir, outDir);

    std::printf("%s (%d failed check%s)\n", failures == 0 ? "VIDEO_IO TESTS PASSED" : "VIDEO_IO TESTS FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
