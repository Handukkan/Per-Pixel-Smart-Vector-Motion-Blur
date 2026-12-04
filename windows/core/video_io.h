// video_io.h - OpenVectorBlur video input / output with FFmpeg (Windows port).
//
// Replaces the Android MediaExtractor / MediaCodec / MediaMuxer / MediaMetadataRetriever code
// of VideoBlurProcessor.kt:
//   * VideoSource  - open a video, read its properties, decode frames (random access for the
//                    live preview, sequential for tests).
//   * exportVideo  - decode every frame, hand (previous, current, next) to a FrameProcessor,
//                    encode the result as H.264 in an MP4 and copy the audio track unchanged.
//
// No GUI, no OpenGL and no FFmpeg types in this header, so the module can be tested alone
// (tests/video_io_test.cpp) and the GUI never needs to include FFmpeg.
//
// Conventions
//   * All paths are UTF-8 (also on Windows).
//   * Frames are RGBA8, TOP-DOWN rows, alpha always 255, in the video's CODED orientation.
//     The rotation stored in the file is reported in VideoInfo::rotationDegrees and is
//     written to the output file unchanged; pixels are never rotated.
//   * Gray frames use the Android luma formula, (77 R + 150 G + 29 B) >> 8, same row order.
//   * Times are relative to the start of the file, so the first video frame is at ~0.
//   * Functions return false / ok == false plus a readable message; nothing throws.
//   * Software decoding only. 8-bit SDR output (HDR sources are converted without tone mapping).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ovb {

// ---------------------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------------------

using VideoLogSink = std::function<void(const std::string& line)>;

// Receives this module's own messages (encoder chosen, audio dropped, ...) and FFmpeg's
// warnings / errors. Thread-safe. Pass an empty function to remove the sink.
void setVideoLogSink(VideoLogSink sink);

// ---------------------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------------------

struct VideoInfo {
    std::string path;
    int width = 0;                  // coded size; rotation NOT applied
    int height = 0;
    int rotationDegrees = 0;        // clockwise 0/90/180/270 to display upright (Android convention)
    double fps = 0.0;               // average frame rate
    int64_t durationMs = 0;
    int64_t frameCount = 0;         // video frames (container frame count, or packets counted)
    int64_t bitRate = 0;            // video bits per second, 0 if unknown
    std::string container;          // e.g. "mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"
    std::string videoCodec;         // e.g. "h264", "hevc"
    std::string pixelFormat;        // e.g. "yuv420p"
    std::string colorInfo;          // e.g. "bt709 / tv" (for the log)

    bool hasAudio = false;
    std::string audioCodec;         // e.g. "aac"
    int audioSampleRate = 0;
    int audioChannels = 0;
    // Only filled by open(..., fullScan = true):
    int64_t audioPackets = 0;
    int64_t firstVideoPtsUs = 0;    // relative to the start of the container
    int64_t firstAudioPtsUs = 0;
};

struct Frame {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba;      // width*height*4, top-down, alpha 255
    std::vector<uint8_t> gray;      // width*height luma, same rows (empty if not requested)
    int64_t ptsUs = 0;              // presentation time, microseconds, relative to file start
    int64_t srcPts = 0;             // same time in the source stream's time base (used by exportVideo)
};
using FramePtr = std::shared_ptr<Frame>;

// The frame at the requested time and its neighbours. At the first / last frame of the video
// the missing neighbour is the current frame itself (the pointers alias), as in the Android app.
struct FrameWindow {
    FramePtr prev;
    FramePtr curr;
    FramePtr next;
};

// ---------------------------------------------------------------------------------------
// VideoSource
// ---------------------------------------------------------------------------------------

class VideoSource {
public:
    VideoSource();
    ~VideoSource();
    VideoSource(const VideoSource&) = delete;
    VideoSource& operator=(const VideoSource&) = delete;

    // Opens the file and reads its properties. Fails with a clear message for: missing /
    // unreadable file, not a media file, no video stream (or cover art only), a video codec
    // this build cannot decode, or an invalid frame size.
    // fullScan = true also reads every packet once to fill VideoInfo::audioPackets and the
    // first-timestamp fields (used by the tests; costs one pass over the file).
    // The container frame count is used when present; otherwise packets are counted.
    bool open(const std::string& utf8Path, std::string* err = nullptr, bool fullScan = false);
    void close();
    bool isOpen() const;
    const VideoInfo& info() const;

    // Random access for the live preview: the frame shown at timeMs (the last frame whose
    // presentation time is <= timeMs) plus its neighbours. timeMs is clamped to the video.
    // maxDim > 0 scales the frames down so the longer side is at most maxDim (the Android
    // preview used 1920); 0 keeps the full size. Requesting a time inside the previously
    // returned frame's display interval returns the cached window.
    bool decodeWindowAt(int64_t timeMs, int maxDim, FrameWindow& out, std::string* err = nullptr);

    // Sequential access from the start. readNext() sets *eof = true (and returns true) after
    // the last frame. maxDim as above.
    bool rewind(std::string* err = nullptr);
    bool readNext(Frame& out, bool* eof, std::string* err = nullptr, int maxDim = 0);

    // Internal: used by exportVideo() (needs the demuxer to route audio packets).
    struct Impl;
    Impl* internal() { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------------------

// The per-frame work of the export (optical flow + GPU blur in the app, a plain copy in tests).
class FrameProcessor {
public:
    virtual ~FrameProcessor() = default;

    // Called once before the first frame. Return false (with err) to abort the export.
    virtual bool begin(const VideoInfo& info, std::string* err) {
        (void)info;
        (void)err;
        return true;
    }

    // prev / curr / next are consecutive frames; at the first / last frame the missing
    // neighbour is curr itself. Write the processed version of curr to outRgba
    // (width*height*4 bytes, top-down, same size as the input). Return false (with err) to abort.
    virtual bool process(const Frame& prev, const Frame& curr, const Frame& next,
                         uint8_t* outRgba, std::string* err) = 0;

    // Always called once after begin() succeeded (also after an error or a cancel).
    virtual void end() {}
};

struct ExportOptions {
    // Try hardware H.264 encoders (NVIDIA NVENC, AMD AMF, Intel Quick Sync) first and fall
    // back to the software x264 encoder. Each candidate is verified with a trial encode.
    bool preferHardwareEncoder = true;
    // Force one encoder by FFmpeg name (e.g. "libx264", "h264_qsv"); empty = automatic.
    std::string forceEncoder;
    // Copy the first audio track unchanged (as the Android app does).
    bool copyAudio = true;
};

struct ExportResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;              // set when !ok && !cancelled
    std::string encoder;            // encoder actually used, e.g. "h264_qsv" or "libx264"
    bool hardwareEncoder = false;
    int64_t framesWritten = 0;
    bool audioCopied = false;
    std::string audioNote;          // why audio was not copied (empty if copied or none present)
};

// done = frames written so far, total = frames expected (0 if unknown).
using ProgressFn = std::function<void(int64_t done, int64_t total)>;

// Decodes inPath frame by frame, calls processor.process() for each, encodes H.264 into an
// MP4 at outPath and copies the audio. Frame count, per-frame timestamps (also for variable
// frame rate), audio timing and the rotation flag of the source are preserved. Bitrate follows
// the source (fallback width*height*fps*0.1, limited to 1..100 Mbit/s), keyframe every second.
// If cancel becomes true the export stops, the partial output file is deleted and
// result.cancelled is set. On any failure the partial output file is deleted too.
// Odd frame sizes are encoded with the last column / row cropped (H.264 4:2:0 needs even sizes).
ExportResult exportVideo(const std::string& inPath, const std::string& outPath,
                         FrameProcessor& processor, const ExportOptions& options = ExportOptions(),
                         const ProgressFn& progress = ProgressFn(),
                         const std::atomic<bool>* cancel = nullptr);

}  // namespace ovb
