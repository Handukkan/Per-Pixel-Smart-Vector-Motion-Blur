// video_io.cpp - FFmpeg video input / output for OpenVectorBlur (Windows port).
// See video_io.h for the contract.
//
// Written against the FFmpeg 7 / 8 / 9 API (libavcodec 61-63, libavformat 61-63, libswscale 8-10):
//   * rotation is read / written through AVCodecParameters::coded_side_data
//     (AVStream::side_data and av_stream_get_side_data() were removed),
//   * AVCodec::pix_fmts is not used (removed in 8.0): encoder pixel formats are probed by
//     opening the encoder,
//   * av_find_best_stream() is called without a decoder out-parameter (its const-ness changed),
//   * the long-standing libswscale API (sws_getContext / sws_scale / sws_setColorspaceDetails)
//     is used for colour conversion; it is kept by the swscale rewrite in FFmpeg 9.

#include "video_io.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/display.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/mathematics.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

namespace ovb {
namespace {

// ---------------------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------------------

std::mutex gSinkMutex;
VideoLogSink gSink;

void emitLog(const std::string& line) {
    VideoLogSink sink;
    {
        std::lock_guard<std::mutex> lock(gSinkMutex);
        sink = gSink;
    }
    if (sink) sink(line);
}

void logf(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    emitLog(buf);
}

// FFmpeg may call this from decoder / encoder threads.
void ffmpegLogCallback(void* avcl, int level, const char* fmt, va_list vl) {
    if (level > AV_LOG_WARNING) return;   // keep warnings and errors only
    char line[1024];
    int printPrefix = 1;
    av_log_format_line(avcl, level, fmt, vl, line, static_cast<int>(sizeof line), &printPrefix);
    std::string s = line;
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    if (!s.empty()) emitLog("[ffmpeg] " + s);
}

std::once_flag gInitFlag;

void ensureInit() {
    std::call_once(gInitFlag, [] {
        av_log_set_level(AV_LOG_WARNING);
        av_log_set_callback(ffmpegLogCallback);
    });
}

// ---------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------

std::string ffErr(int code) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    if (av_strerror(code, buf, sizeof buf) < 0) std::snprintf(buf, sizeof buf, "FFmpeg error %d", code);
    return buf;
}

void setError(std::string* e, const std::string& m) {
    if (e) *e = m;
}

const AVRational kUsTb = {1, 1000000};
const AVRational kMsTb = {1, 1000};
const AVRational kAvTb = {1, AV_TIME_BASE};

int64_t toUs(int64_t ts, AVRational tb) { return av_rescale_q(ts, tb, kUsTb); }

bool validRational(AVRational r) { return r.num > 0 && r.den > 0; }

// Deletes a file given as UTF-8 (std::remove would use the ANSI code page on Windows).
void removeFileUtf8(const std::string& path) {
    if (path.empty()) return;
#ifdef _WIN32
    const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (n <= 0) return;
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], n);
    _wremove(w.c_str());
#else
    std::remove(path.c_str());
#endif
}

// ---------------------------------------------------------------------------------------
// RAII wrappers
// ---------------------------------------------------------------------------------------

struct InFmtDel {
    void operator()(AVFormatContext* p) const {
        if (p) avformat_close_input(&p);
    }
};
struct OutFmtDel {
    void operator()(AVFormatContext* p) const {
        if (!p) return;
        if (p->pb && p->oformat && !(p->oformat->flags & AVFMT_NOFILE)) avio_closep(&p->pb);
        avformat_free_context(p);
    }
};
struct CodecDel {
    void operator()(AVCodecContext* p) const {
        if (p) avcodec_free_context(&p);
    }
};
struct AvFrameDel {
    void operator()(AVFrame* p) const {
        if (p) av_frame_free(&p);
    }
};
struct PacketDel {
    void operator()(AVPacket* p) const {
        if (p) av_packet_free(&p);
    }
};
struct SwsDel {
    void operator()(SwsContext* p) const {
        if (p) sws_freeContext(p);
    }
};

using InFmtPtr = std::unique_ptr<AVFormatContext, InFmtDel>;
using OutFmtPtr = std::unique_ptr<AVFormatContext, OutFmtDel>;
using CodecPtr = std::unique_ptr<AVCodecContext, CodecDel>;
using AvFramePtr = std::unique_ptr<AVFrame, AvFrameDel>;
using PacketPtr = std::unique_ptr<AVPacket, PacketDel>;
using SwsPtr = std::unique_ptr<SwsContext, SwsDel>;

// ---------------------------------------------------------------------------------------
// Colour handling
//
// Decoding uses the matrix and range the stream is tagged with; when untagged the usual player
// heuristic applies (BT.709 above 1024x576, BT.601 otherwise). The encoder converts back with
// the SAME matrix and tags the output accordingly, so colours survive the round trip.
// ---------------------------------------------------------------------------------------

struct ColorSpec {
    int swsCs = SWS_CS_ITU601;
    AVColorSpace space = AVCOL_SPC_SMPTE170M;
    AVColorPrimaries prim = AVCOL_PRI_SMPTE170M;
    AVColorTransferCharacteristic trc = AVCOL_TRC_SMPTE170M;
};

bool primariesKnown(AVColorPrimaries p) {
    return p != AVCOL_PRI_UNSPECIFIED && p != AVCOL_PRI_RESERVED && p != AVCOL_PRI_RESERVED0;
}
bool trcKnown(AVColorTransferCharacteristic t) {
    return t != AVCOL_TRC_UNSPECIFIED && t != AVCOL_TRC_RESERVED && t != AVCOL_TRC_RESERVED0;
}

ColorSpec resolveColor(AVColorSpace cs, AVColorPrimaries pri, AVColorTransferCharacteristic trc, int w, int h) {
    ColorSpec c;
    bool known = true;
    switch (cs) {
        case AVCOL_SPC_BT709:
            c.swsCs = SWS_CS_ITU709;
            c.space = AVCOL_SPC_BT709;
            break;
        case AVCOL_SPC_BT470BG:
            c.swsCs = SWS_CS_ITU601;
            c.space = AVCOL_SPC_BT470BG;
            break;
        case AVCOL_SPC_SMPTE170M:
            c.swsCs = SWS_CS_ITU601;
            c.space = AVCOL_SPC_SMPTE170M;
            break;
        case AVCOL_SPC_SMPTE240M:
            c.swsCs = SWS_CS_SMPTE240M;
            c.space = AVCOL_SPC_SMPTE240M;
            break;
        case AVCOL_SPC_FCC:
            c.swsCs = SWS_CS_FCC;
            c.space = AVCOL_SPC_FCC;
            break;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            c.swsCs = SWS_CS_BT2020;
            c.space = cs;
            break;
        default:
            known = false;
            break;
    }
    if (!known) {
        const bool hd = (w > 1024 || h > 576);
        c.swsCs = hd ? SWS_CS_ITU709 : SWS_CS_ITU601;
        c.space = hd ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
    }

    // Primaries / transfer: keep the source's when it states them, otherwise follow the matrix.
    if (primariesKnown(pri)) {
        c.prim = pri;
    } else if (c.space == AVCOL_SPC_BT709) {
        c.prim = AVCOL_PRI_BT709;
    } else if (c.swsCs == SWS_CS_BT2020) {
        c.prim = AVCOL_PRI_BT2020;
    } else if (c.space == AVCOL_SPC_BT470BG) {
        c.prim = AVCOL_PRI_BT470BG;
    } else {
        c.prim = AVCOL_PRI_SMPTE170M;
    }
    if (trcKnown(trc)) {
        c.trc = trc;
    } else if (c.space == AVCOL_SPC_BT709) {
        c.trc = AVCOL_TRC_BT709;
    } else if (c.swsCs == SWS_CS_BT2020) {
        c.trc = AVCOL_TRC_BT2020_10;
    } else {
        c.trc = AVCOL_TRC_SMPTE170M;
    }
    return c;
}

bool isFullRange(const AVFrame* f) {
    if (f->color_range == AVCOL_RANGE_JPEG) return true;
    if (f->color_range == AVCOL_RANGE_MPEG) return false;
    // Unspecified: the deprecated "yuvj" pixel formats mean full range.
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(f->format));
    return d && d->name && std::strncmp(d->name, "yuvj", 4) == 0;
}

std::string colorDescription(AVColorSpace cs, AVColorRange range) {
    const char* a = av_color_space_name(cs);
    const char* b = av_color_range_name(range);
    return std::string(a ? a : "?") + " / " + (b ? b : "?");
}

// ---------------------------------------------------------------------------------------
// Decoded frame -> RGBA (with the colour matrix handled), cached swscale context
// ---------------------------------------------------------------------------------------

class RgbaConverter {
public:
    bool convert(const AVFrame* f, int dstW, int dstH, uint8_t* dst, int dstStride, std::string* err) {
        AVPixelFormat sf = static_cast<AVPixelFormat>(f->format);
        const bool full = isFullRange(f);
        // The "yuvj*" pixel formats are deprecated (swscale warns about them): use the plain format;
        // the full range is passed to swscale explicitly below.
        if (const AVPixFmtDescriptor* jd = av_pix_fmt_desc_get(sf)) {
            if (jd->name && std::strncmp(jd->name, "yuvj", 4) == 0) {
                const std::string plain = std::string("yuv") + (jd->name + 4);   // "yuvj420p" -> "yuv420p"
                const AVPixelFormat pf = av_get_pix_fmt(plain.c_str());
                if (pf != AV_PIX_FMT_NONE) sf = pf;
            }
        }
        const ColorSpec cs = resolveColor(f->colorspace, f->color_primaries, f->color_trc, f->width, f->height);
        const int flags = (dstW != f->width || dstH != f->height) ? SWS_AREA : SWS_BILINEAR;
        const Key k = {sf, f->width, f->height, dstW, dstH, cs.swsCs, full, flags};

        if (!sws_ || !sameKey(k, key_)) {
            sws_.reset(sws_getContext(f->width, f->height, sf, dstW, dstH, AV_PIX_FMT_RGBA, flags,
                                      nullptr, nullptr, nullptr));
            if (!sws_) {
                const char* n = av_get_pix_fmt_name(sf);
                setError(err, std::string("Cannot convert the video's pixel format '") + (n ? n : "?") +
                                  "' to RGB");
                return false;
            }
            key_ = k;
            const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(sf);
            if (d && !(d->flags & AV_PIX_FMT_FLAG_RGB) && d->nb_components >= 3) {
                const int* coef = sws_getCoefficients(cs.swsCs);
                if (sws_setColorspaceDetails(sws_.get(), coef, full ? 1 : 0,
                                             sws_getCoefficients(SWS_CS_DEFAULT), 1, 0, 1 << 16, 1 << 16) < 0) {
                    logf("warning: could not set the colour matrix; using the swscale default");
                }
            }
        }

        uint8_t* dstData[4] = {dst, nullptr, nullptr, nullptr};
        int dstLinesize[4] = {dstStride, 0, 0, 0};
        const int rows = sws_scale(sws_.get(), f->data, f->linesize, 0, f->height, dstData, dstLinesize);
        if (rows <= 0) {
            setError(err, "Colour conversion of a decoded frame failed");
            return false;
        }
        return true;
    }

private:
    struct Key {
        AVPixelFormat fmt;
        int w, h, dw, dh, cs;
        bool full;
        int flags;
    };
    static bool sameKey(const Key& a, const Key& b) {
        return a.fmt == b.fmt && a.w == b.w && a.h == b.h && a.dw == b.dw && a.dh == b.dh && a.cs == b.cs &&
               a.full == b.full && a.flags == b.flags;
    }
    SwsPtr sws_;
    Key key_ = {AV_PIX_FMT_NONE, 0, 0, 0, 0, 0, false, 0};
};

// Alpha := 255 and Android's integer luma (Rec.601): (77 R + 150 G + 29 B) >> 8.
void finishRgba(uint8_t* rgba, int w, int h, uint8_t* gray) {
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    for (size_t i = 0; i < n; ++i) {
        uint8_t* p = rgba + i * 4;
        p[3] = 255;
        if (gray) gray[i] = static_cast<uint8_t>((77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8);
    }
}

// Clockwise degrees (0/90/180/270) from the stream's display matrix (or the legacy "rotate" tag).
int readRotationClockwise(const AVStream* st) {
    double ccw = 0.0;
    bool have = false;
    const AVCodecParameters* par = st->codecpar;
    const AVPacketSideData* sd =
        av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
    if (sd && sd->size >= sizeof(int32_t) * 9) {
        const double theta = av_display_rotation_get(reinterpret_cast<const int32_t*>(sd->data));
        if (!std::isnan(theta)) {
            ccw = theta;
            have = true;
        }
    }
    if (!have) {
        const AVDictionaryEntry* e = av_dict_get(st->metadata, "rotate", nullptr, 0);
        if (e && e->value) {
            ccw = -std::atof(e->value);   // the old "rotate" tag is clockwise
            have = true;
        }
    }
    if (!have) return 0;
    int cw = static_cast<int>(std::lround(-ccw / 90.0)) * 90;
    cw %= 360;
    if (cw < 0) cw += 360;
    return cw;
}

}  // namespace

// ---------------------------------------------------------------------------------------
// VideoSource::Impl
// ---------------------------------------------------------------------------------------

struct VideoSource::Impl {
    VideoInfo info;
    InFmtPtr fmt;
    CodecPtr dec;
    PacketPtr pkt;
    AvFramePtr frm;
    int vIdx = -1;
    int aIdx = -1;
    AVRational vtb = {1, 1000};
    AVRational atb = {1, 1000};
    AVRational frameRate = {0, 1};   // average frame rate, exact
    int64_t vOrigin = 0;             // container start offset in the video / audio time base
    int64_t aOrigin = 0;
    int64_t frameDurTs = 1;          // one frame in the video time base
    int64_t lastTs = AV_NOPTS_VALUE;
    int64_t curRel = 0;              // relative pts (video time base) of the frame now in `frm`
    bool flushed = false;
    std::function<void(AVPacket*)> audioTap;   // export: receives the audio packets seen while decoding
    RgbaConverter conv;

    struct Cache {
        bool valid = false;
        int maxDim = 0;
        int64_t fromRel = 0;
        int64_t toRel = 0;
        FrameWindow win;
    } cache;

    AVStream* vs() const { return fmt->streams[vIdx]; }
    AVStream* as() const { return aIdx >= 0 ? fmt->streams[aIdx] : nullptr; }

    struct ScanResult {
        int64_t vPackets = 0;
        int64_t aPackets = 0;
        int64_t vMinPts = AV_NOPTS_VALUE;
        int64_t aMinPts = AV_NOPTS_VALUE;
        int64_t vMaxEnd = AV_NOPTS_VALUE;
        std::vector<int64_t> vPtsSample;
    };

    // Reads every packet once (no decoding): counts frames, finds first timestamps.
    void scan(ScanResult& out) {
        PacketPtr p(av_packet_alloc());
        if (!p) return;
        int r;
        while ((r = av_read_frame(fmt.get(), p.get())) >= 0) {
            const int64_t t = p->pts != AV_NOPTS_VALUE ? p->pts : p->dts;
            if (p->stream_index == vIdx) {
                ++out.vPackets;
                if (t != AV_NOPTS_VALUE) {
                    if (out.vMinPts == AV_NOPTS_VALUE || t < out.vMinPts) out.vMinPts = t;
                    const int64_t end = t + std::max<int64_t>(0, p->duration);
                    if (out.vMaxEnd == AV_NOPTS_VALUE || end > out.vMaxEnd) out.vMaxEnd = end;
                    if (out.vPtsSample.size() < 240) out.vPtsSample.push_back(t);
                }
            } else if (p->stream_index == aIdx) {
                ++out.aPackets;
                if (t != AV_NOPTS_VALUE && (out.aMinPts == AV_NOPTS_VALUE || t < out.aMinPts)) out.aMinPts = t;
            }
            av_packet_unref(p.get());
        }
        if (r != AVERROR_EOF && r < 0) logf("warning: reading stopped early while scanning the file: %s", ffErr(r).c_str());
    }

    static AVRational rateFromSample(std::vector<int64_t> s, AVRational tb) {
        if (s.size() < 2) return AVRational{0, 1};
        std::sort(s.begin(), s.end());
        std::vector<int64_t> d;
        for (size_t i = 1; i < s.size(); ++i)
            if (s[i] > s[i - 1]) d.push_back(s[i] - s[i - 1]);
        if (d.empty()) return AVRational{0, 1};
        std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
        const int64_t median = d[d.size() / 2];
        // fps = 1 / (median * tb)
        return av_d2q(static_cast<double>(tb.den) / (static_cast<double>(median) * tb.num), 100000);
    }

    bool openFile(const std::string& path, bool fullScan, std::string* err) {
        info = VideoInfo();
        info.path = path;

        AVFormatContext* raw = nullptr;
        int r = avformat_open_input(&raw, path.c_str(), nullptr, nullptr);
        if (r < 0) {
            std::string why = ffErr(r);
            if (r == AVERROR_INVALIDDATA) why = "this does not look like a video file (" + why + ")";
            setError(err, "Cannot open '" + path + "': " + why);
            return false;
        }
        fmt.reset(raw);

        r = avformat_find_stream_info(fmt.get(), nullptr);
        if (r < 0) {
            setError(err, "Cannot read the stream information of '" + path + "': " + ffErr(r));
            return false;
        }

        vIdx = av_find_best_stream(fmt.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (vIdx < 0) {
            setError(err, vIdx == AVERROR_STREAM_NOT_FOUND ? std::string("The file has no video stream")
                                                           : "Cannot find the video stream: " + ffErr(vIdx));
            return false;
        }
        AVStream* v = vs();
        if (v->disposition & AV_DISPOSITION_ATTACHED_PIC) {
            setError(err, "The file has no video stream (it only contains cover art)");
            return false;
        }
        const AVCodecParameters* par = v->codecpar;

        const AVCodec* codec = avcodec_find_decoder(par->codec_id);
        if (!codec) {
            setError(err, std::string("This build cannot decode the video codec '") + avcodec_get_name(par->codec_id) +
                              "' (unsupported codec)");
            return false;
        }
        dec.reset(avcodec_alloc_context3(codec));
        pkt.reset(av_packet_alloc());
        frm.reset(av_frame_alloc());
        if (!dec || !pkt || !frm) {
            setError(err, "Out of memory");
            return false;
        }
        r = avcodec_parameters_to_context(dec.get(), par);
        if (r < 0) {
            setError(err, "Cannot set up the video decoder: " + ffErr(r));
            return false;
        }
        dec->pkt_timebase = v->time_base;
        dec->thread_count = 0;   // automatic
        dec->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
        r = avcodec_open2(dec.get(), codec, nullptr);
        if (r < 0) {
            setError(err, std::string("Cannot open the video decoder '") + codec->name + "': " + ffErr(r));
            return false;
        }

        vtb = v->time_base;
        info.width = dec->width > 0 ? dec->width : par->width;
        info.height = dec->height > 0 ? dec->height : par->height;
        if (info.width <= 0 || info.height <= 0) {
            setError(err, "The video has an invalid frame size");
            return false;
        }
        info.rotationDegrees = readRotationClockwise(v);
        info.container = (fmt->iformat && fmt->iformat->name) ? fmt->iformat->name : "";
        info.videoCodec = avcodec_get_name(par->codec_id);
        const char* pfn = av_get_pix_fmt_name(static_cast<AVPixelFormat>(par->format));
        info.pixelFormat = pfn ? pfn : "";
        info.colorInfo = colorDescription(par->color_space, par->color_range);

        aIdx = av_find_best_stream(fmt.get(), AVMEDIA_TYPE_AUDIO, -1, vIdx, nullptr, 0);
        if (aIdx < 0) aIdx = -1;
        if (aIdx >= 0) {
            const AVStream* a = as();
            atb = a->time_base;
            info.hasAudio = true;
            info.audioCodec = avcodec_get_name(a->codecpar->codec_id);
            info.audioSampleRate = a->codecpar->sample_rate;
            info.audioChannels = a->codecpar->ch_layout.nb_channels;
        }

        info.bitRate = par->bit_rate > 0 ? par->bit_rate : 0;
        if (info.bitRate == 0 && fmt->bit_rate > 0) {
            const int64_t audioBits = aIdx >= 0 ? as()->codecpar->bit_rate : 0;
            info.bitRate = std::max<int64_t>(0, fmt->bit_rate - std::max<int64_t>(0, audioBits));
        }

        // Timeline origin: container start, so audio / video keep their relative offset.
        const int64_t startUs = (fmt->start_time != AV_NOPTS_VALUE) ? fmt->start_time : 0;
        vOrigin = av_rescale_q(startUs, kAvTb, vtb);
        aOrigin = aIdx >= 0 ? av_rescale_q(startUs, kAvTb, atb) : 0;

        AVRational fr = v->avg_frame_rate;
        if (!validRational(fr)) fr = av_guess_frame_rate(fmt.get(), v, nullptr);

        const bool needScan = fullScan || v->nb_frames <= 0 || !validRational(fr);
        ScanResult sc;
        if (needScan) {
            scan(sc);
            if (!validRational(fr)) fr = rateFromSample(sc.vPtsSample, vtb);
        }
        frameRate = fr;
        info.fps = validRational(fr) ? av_q2d(fr) : 0.0;
        frameDurTs = validRational(fr) ? std::max<int64_t>(1, av_rescale_q(1, av_inv_q(fr), vtb)) : 1;

        info.frameCount = needScan ? sc.vPackets : v->nb_frames;
        if (info.frameCount <= 0) {
            setError(err, "The video stream contains no frames");
            return false;
        }

        if (fmt->duration > 0) {
            info.durationMs = fmt->duration / 1000;   // AV_TIME_BASE is microseconds
        } else if (v->duration > 0) {
            info.durationMs = av_rescale_q(v->duration, vtb, kMsTb);
        } else if (needScan && sc.vMaxEnd != AV_NOPTS_VALUE && sc.vMinPts != AV_NOPTS_VALUE) {
            info.durationMs = av_rescale_q(sc.vMaxEnd - sc.vMinPts, vtb, kMsTb);
        }

        if (fullScan) {
            info.audioPackets = sc.aPackets;
            if (sc.vMinPts != AV_NOPTS_VALUE) info.firstVideoPtsUs = toUs(sc.vMinPts - vOrigin, vtb);
            if (sc.aMinPts != AV_NOPTS_VALUE) info.firstAudioPtsUs = toUs(sc.aMinPts - aOrigin, atb);
        }

        if (needScan && !seekStart(err)) return false;   // the scan left the demuxer at the end
        return true;
    }

    // Opens the demuxer again (used when a format cannot seek back to the start).
    bool reopenDemuxer(std::string* err) {
        AVFormatContext* raw = nullptr;
        int r = avformat_open_input(&raw, info.path.c_str(), nullptr, nullptr);
        if (r < 0) {
            setError(err, "Cannot reopen '" + info.path + "': " + ffErr(r));
            return false;
        }
        fmt.reset(raw);
        r = avformat_find_stream_info(fmt.get(), nullptr);
        if (r < 0 || vIdx >= static_cast<int>(fmt->nb_streams) || aIdx >= static_cast<int>(fmt->nb_streams)) {
            setError(err, "Cannot reopen '" + info.path + "'");
            return false;
        }
        return true;
    }

    void resetDecoderState() {
        avcodec_flush_buffers(dec.get());
        flushed = false;
        lastTs = AV_NOPTS_VALUE;
        cache.valid = false;
    }

    bool seekStart(std::string* err) {
        const int64_t ts = vs()->start_time != AV_NOPTS_VALUE ? vs()->start_time : 0;
        if (av_seek_frame(fmt.get(), vIdx, ts, AVSEEK_FLAG_BACKWARD) < 0) {
            if (!reopenDemuxer(err)) return false;
        }
        resetDecoderState();
        return true;
    }

    // Seeks to the keyframe at or before absTs (video time base).
    bool seekTo(int64_t absTs, std::string* err) {
        if (av_seek_frame(fmt.get(), vIdx, absTs, AVSEEK_FLAG_BACKWARD) < 0) return seekStart(err);
        resetDecoderState();
        return true;
    }

    int64_t frameTs(const AVFrame* f) {
        int64_t t = f->best_effort_timestamp;
        if (t == AV_NOPTS_VALUE) t = f->pts;
        if (t == AV_NOPTS_VALUE) t = (lastTs == AV_NOPTS_VALUE) ? vOrigin : lastTs + frameDurTs;
        lastTs = t;
        return t;
    }

    // Decodes the next frame into `frm` (curRel is set). Returns 1 = frame, 0 = end of video, -1 = error.
    // While demuxing, audio packets are passed to audioTap (export) and other streams are dropped.
    int nextFrame(std::string* err) {
        for (;;) {
            int r = avcodec_receive_frame(dec.get(), frm.get());
            if (r == 0) {
                curRel = frameTs(frm.get()) - vOrigin;
                return 1;
            }
            if (r == AVERROR_EOF) return 0;
            if (r != AVERROR(EAGAIN)) {
                setError(err, "Video decoding failed: " + ffErr(r));
                return -1;
            }
            if (flushed) return 0;   // flushing but no more frames: treat as the end

            r = av_read_frame(fmt.get(), pkt.get());
            if (r < 0) {
                if (r != AVERROR_EOF) logf("warning: reading the file stopped early: %s", ffErr(r).c_str());
                flushed = true;
                avcodec_send_packet(dec.get(), nullptr);   // enter draining mode
                continue;
            }
            if (pkt->stream_index == vIdx) {
                const int sr = avcodec_send_packet(dec.get(), pkt.get());
                av_packet_unref(pkt.get());
                if (sr == AVERROR_INVALIDDATA) {
                    logf("warning: a corrupt video packet was skipped");
                } else if (sr < 0 && sr != AVERROR(EAGAIN)) {
                    setError(err, "Video decoding failed: " + ffErr(sr));
                    return -1;
                }
            } else {
                if (pkt->stream_index == aIdx && audioTap) audioTap(pkt.get());
                av_packet_unref(pkt.get());
            }
        }
    }

    bool toFrame(const AVFrame* f, int64_t rel, int maxDim, bool wantGray, Frame& out, std::string* err) {
        int dw = f->width;
        int dh = f->height;
        if (maxDim > 0 && std::max(dw, dh) > maxDim) {
            const double s = static_cast<double>(maxDim) / static_cast<double>(std::max(dw, dh));
            dw = std::max(2, static_cast<int>(std::lround(f->width * s)));
            dh = std::max(2, static_cast<int>(std::lround(f->height * s)));
        }
        out.width = dw;
        out.height = dh;
        out.rgba.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 4u);
        if (!conv.convert(f, dw, dh, out.rgba.data(), dw * 4, err)) return false;
        if (wantGray) out.gray.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh));
        else out.gray.clear();
        finishRgba(out.rgba.data(), dw, dh, wantGray ? out.gray.data() : nullptr);
        out.srcPts = rel;
        out.ptsUs = toUs(rel, vtb);
        return true;
    }

    bool sizeMatches(const AVFrame* f, std::string* err) const {
        if (f->width == info.width && f->height == info.height) return true;
        setError(err, "The video changes its resolution part-way through, which is not supported");
        return false;
    }

    struct Held {
        AvFramePtr f;
        int64_t rel = 0;
    };

    bool decodeWindowAt(int64_t timeMs, int maxDim, FrameWindow& out, std::string* err) {
        if (timeMs < 0) timeMs = 0;
        if (info.durationMs > 0 && timeMs > info.durationMs) timeMs = info.durationMs;
        const int64_t target = av_rescale_q(timeMs, kMsTb, vtb);

        if (cache.valid && cache.maxDim == maxDim && target >= cache.fromRel && target < cache.toRel) {
            out = cache.win;
            return true;
        }

        // Start one frame early so the previous frame is decoded as well.
        const int64_t seekAbs = vOrigin + std::max<int64_t>(0, target - frameDurTs);
        if (!seekTo(seekAbs, err)) return false;

        Held a, b, n;   // a = frame before the shown one, b = shown frame (last with pts <= target), n = next
        for (;;) {
            const int rc = nextFrame(err);
            if (rc < 0) return false;
            if (rc == 0) break;
            if (!sizeMatches(frm.get(), err)) return false;
            Held h;
            h.f.reset(av_frame_clone(frm.get()));
            h.rel = curRel;
            if (!h.f) {
                setError(err, "Out of memory");
                return false;
            }
            if (curRel <= target) {
                a = std::move(b);
                b = std::move(h);
            } else {
                n = std::move(h);
                break;
            }
        }
        if (!b.f && !n.f) {
            setError(err, "No frame could be decoded at this position");
            return false;
        }

        const bool beforeFirst = !b.f;   // target earlier than the first frame
        Held n2;
        if (beforeFirst) {
            const int rc = nextFrame(err);
            if (rc < 0) return false;
            if (rc == 1) {
                n2.f.reset(av_frame_clone(frm.get()));
                n2.rel = curRel;
            }
        }

        FrameWindow w;
        auto make = [&](const Held& h, FramePtr& dst) -> bool {
            dst = std::make_shared<Frame>();
            return toFrame(h.f.get(), h.rel, maxDim, true, *dst, err);
        };
        if (!beforeFirst) {
            if (!make(b, w.curr)) return false;
            if (a.f) {
                if (!make(a, w.prev)) return false;
            } else {
                w.prev = w.curr;
            }
            if (n.f) {
                if (!make(n, w.next)) return false;
            } else {
                w.next = w.curr;
            }
            cache.fromRel = b.rel;
            cache.toRel = n.f ? n.rel : INT64_MAX;
        } else {
            if (!make(n, w.curr)) return false;
            w.prev = w.curr;
            if (n2.f) {
                if (!make(n2, w.next)) return false;
            } else {
                w.next = w.curr;
            }
            cache.fromRel = INT64_MIN;
            cache.toRel = n2.f ? n2.rel : INT64_MAX;
        }
        cache.maxDim = maxDim;
        cache.win = w;
        cache.valid = true;
        out = w;
        return true;
    }
};

// ---------------------------------------------------------------------------------------
// VideoSource
// ---------------------------------------------------------------------------------------

VideoSource::VideoSource() = default;
VideoSource::~VideoSource() = default;

bool VideoSource::open(const std::string& utf8Path, std::string* err, bool fullScan) {
    ensureInit();
    close();
    auto impl = std::make_unique<Impl>();
    if (!impl->openFile(utf8Path, fullScan, err)) return false;
    const VideoInfo& i = impl->info;
    logf("Opened '%s': %s %dx%d %s, %.3f fps, %lld frames, %lld ms, rotation %d, color %s, audio %s",
         utf8Path.c_str(), i.videoCodec.c_str(), i.width, i.height, i.pixelFormat.c_str(), i.fps,
         static_cast<long long>(i.frameCount), static_cast<long long>(i.durationMs), i.rotationDegrees,
         i.colorInfo.c_str(), i.hasAudio ? i.audioCodec.c_str() : "none");
    impl_ = std::move(impl);
    return true;
}

void VideoSource::close() { impl_.reset(); }

bool VideoSource::isOpen() const { return impl_ != nullptr; }

const VideoInfo& VideoSource::info() const {
    static const VideoInfo kEmpty;
    return impl_ ? impl_->info : kEmpty;
}

bool VideoSource::decodeWindowAt(int64_t timeMs, int maxDim, FrameWindow& out, std::string* err) {
    if (!impl_) {
        setError(err, "No video is open");
        return false;
    }
    return impl_->decodeWindowAt(timeMs, maxDim, out, err);
}

bool VideoSource::rewind(std::string* err) {
    if (!impl_) {
        setError(err, "No video is open");
        return false;
    }
    return impl_->seekStart(err);
}

bool VideoSource::readNext(Frame& out, bool* eof, std::string* err, int maxDim) {
    if (!impl_) {
        setError(err, "No video is open");
        return false;
    }
    bool dummy = false;
    bool* e = eof ? eof : &dummy;
    const int rc = impl_->nextFrame(err);
    if (rc < 0) return false;
    if (rc == 0) {
        *e = true;
        return true;
    }
    *e = false;
    if (!impl_->sizeMatches(impl_->frm.get(), err)) return false;
    return impl_->toFrame(impl_->frm.get(), impl_->curRel, maxDim, true, out, err);
}

// ---------------------------------------------------------------------------------------
// Encoder selection
// ---------------------------------------------------------------------------------------

namespace {

struct EncParams {
    int w = 0;                      // encoded size (even)
    int h = 0;
    AVPixelFormat pf = AV_PIX_FMT_YUV420P;
    AVRational tb = {1, 90000};
    AVRational fr = {30, 1};
    AVRational sar = {0, 1};
    int gop = 30;
    int64_t bitrate = 4000000;
    ColorSpec cs;
};

// Audio codecs that are standard in MP4 files and play in common players. Others (Vorbis, PCM, WMA,
// DTS, ...) are not copied: the Android muxer refused them too, and an MP4 whose audio most players
// cannot play is worse than a clear "no audio" note.
bool audioCodecFitsMp4(AVCodecID id) {
    switch (id) {
        case AV_CODEC_ID_AAC:
        case AV_CODEC_ID_MP3:
        case AV_CODEC_ID_MP2:
        case AV_CODEC_ID_AC3:
        case AV_CODEC_ID_EAC3:
        case AV_CODEC_ID_ALAC:
        case AV_CODEC_ID_OPUS:
        case AV_CODEC_ID_FLAC:
            return true;
        default:
            return false;
    }
}

bool isHardwareName(const std::string& n) {
    static const char* const kParts[] = {"nvenc", "amf", "qsv", "_mf", "vaapi", "videotoolbox"};
    for (const char* p : kParts)
        if (n.find(p) != std::string::npos) return true;
    return false;
}

// Hardware encoders first (when allowed), the software x264 encoder as the guaranteed baseline.
std::vector<std::string> encoderCandidates(const ExportOptions& o) {
    if (!o.forceEncoder.empty()) return {o.forceEncoder};
    std::vector<std::string> c;
    if (o.preferHardwareEncoder) {
        c.push_back("h264_nvenc");   // NVIDIA
        c.push_back("h264_amf");     // AMD
        c.push_back("h264_qsv");     // Intel Quick Sync
    }
    c.push_back("libx264");
    return c;
}

void setOpt(AVCodecContext* c, const char* key, const char* value) {
    if (!c->priv_data) return;
    const int r = av_opt_set(c->priv_data, key, value, 0);
    if (r < 0) {
        logf("note: encoder '%s' does not accept %s=%s (%s)", c->codec ? c->codec->name : "?", key, value,
             ffErr(r).c_str());
    }
}

CodecPtr buildEncoder(const AVCodec* codec, const EncParams& p) {
    CodecPtr c(avcodec_alloc_context3(codec));
    if (!c) return CodecPtr();
    c->width = p.w;
    c->height = p.h;
    c->pix_fmt = p.pf;
    c->time_base = p.tb;
    c->framerate = p.fr;
    c->gop_size = p.gop;                 // one keyframe per second, like the Android encoder
    c->bit_rate = p.bitrate;
    c->sample_aspect_ratio = p.sar;
    c->colorspace = p.cs.space;
    c->color_primaries = p.cs.prim;
    c->color_trc = p.cs.trc;
    c->color_range = AVCOL_RANGE_MPEG;
    c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;   // required by MP4
    c->thread_count = 0;                 // automatic (the default of 1 would make x264 single-threaded)

    const std::string name = codec->name;
    if (name == "libx264") {
        setOpt(c.get(), "preset", "veryfast");
    } else if (name == "h264_nvenc") {
        setOpt(c.get(), "preset", "p5");
        setOpt(c.get(), "tune", "hq");
        setOpt(c.get(), "rc", "vbr");
        setOpt(c.get(), "profile", "high");
        c->rc_max_rate = p.bitrate * 3 / 2;
    } else if (name == "h264_amf") {
        setOpt(c.get(), "usage", "transcoding");
        setOpt(c.get(), "quality", "quality");
        setOpt(c.get(), "rc", "vbr_peak");
        setOpt(c.get(), "profile", "high");
        c->rc_max_rate = p.bitrate * 3 / 2;
    } else if (name == "h264_qsv") {
        setOpt(c.get(), "preset", "medium");
        setOpt(c.get(), "profile", "high");
        c->rc_max_rate = p.bitrate * 3 / 2;
    }
    return c;
}

// Encodes one neutral frame and flushes. Catches hardware encoders that open fine but fail to
// encode (missing driver, session limit, unsupported size) before the real export starts.
bool trialEncode(AVCodecContext* c, std::string* why) {
    AvFramePtr f(av_frame_alloc());
    PacketPtr pk(av_packet_alloc());
    if (!f || !pk) {
        *why = "out of memory";
        return false;
    }
    f->format = c->pix_fmt;
    f->width = c->width;
    f->height = c->height;
    int r = av_frame_get_buffer(f.get(), 0);
    if (r < 0) {
        *why = "cannot allocate a frame (" + ffErr(r) + ")";
        return false;
    }
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(c->pix_fmt);
    for (int i = 0; i < AV_NUM_DATA_POINTERS && f->data[i]; ++i) {
        const int shift = (i > 0 && d) ? d->log2_chroma_h : 0;
        const int planeH = (c->height + (1 << shift) - 1) >> shift;
        std::memset(f->data[i], 128, static_cast<size_t>(f->linesize[i]) * static_cast<size_t>(planeH));
    }
    f->pts = 0;
    r = avcodec_send_frame(c, f.get());
    if (r < 0) {
        *why = "the first frame was rejected (" + ffErr(r) + ")";
        return false;
    }
    r = avcodec_send_frame(c, nullptr);   // flush
    if (r < 0 && r != AVERROR_EOF) {
        *why = "flushing failed (" + ffErr(r) + ")";
        return false;
    }
    int packets = 0;
    for (;;) {
        r = avcodec_receive_packet(c, pk.get());
        if (r == 0) {
            ++packets;
            av_packet_unref(pk.get());
            continue;
        }
        if (r == AVERROR_EOF || r == AVERROR(EAGAIN)) break;
        *why = "encoding failed (" + ffErr(r) + ")";
        return false;
    }
    if (packets == 0) {
        *why = "the encoder produced no output";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------
// MP4 writer: H.264 video (+ copied audio, rotation flag)
// ---------------------------------------------------------------------------------------

class Mp4Writer {
public:
    bool open(const std::string& path, const VideoSource::Impl& src, const ExportOptions& opt,
              ExportResult& res, std::string* err) {
        const VideoInfo& vi = src.info;
        const AVStream* sv = src.vs();

        encW_ = vi.width & ~1;   // 4:2:0 needs even sizes
        encH_ = vi.height & ~1;
        srcStride_ = vi.width * 4;
        if (encW_ < 2 || encH_ < 2) {
            setError(err, "The video frame is too small to encode");
            return false;
        }
        if (encW_ != vi.width || encH_ != vi.height) {
            logf("note: odd frame size %dx%d - encoding %dx%d (last column / row cropped)", vi.width, vi.height,
                 encW_, encH_);
        }

        EncParams p;
        p.w = encW_;
        p.h = encH_;
        p.tb = validRational(sv->time_base) ? sv->time_base : AVRational{1, 90000};
        p.fr = validRational(src.frameRate) ? src.frameRate : av_d2q(vi.fps > 0 ? vi.fps : 30.0, 100000);
        if (!validRational(p.fr)) p.fr = AVRational{30, 1};
        p.sar = validRational(sv->sample_aspect_ratio) ? sv->sample_aspect_ratio : AVRational{0, 1};
        const double fps = av_q2d(p.fr);
        p.gop = std::max(1, static_cast<int>(std::lround(fps)));
        int64_t br = vi.bitRate;
        if (br <= 0) br = static_cast<int64_t>(static_cast<double>(encW_) * encH_ * fps * 0.1);
        p.bitrate = std::min<int64_t>(100000000, std::max<int64_t>(1000000, br));
        p.cs = resolveColor(sv->codecpar->color_space, sv->codecpar->color_primaries, sv->codecpar->color_trc,
                            vi.width, vi.height);

        // ---- pick the encoder: first candidate that opens AND survives a trial encode ----
        const AVCodec* chosen = nullptr;
        AVPixelFormat chosenPf = AV_PIX_FMT_NONE;
        std::string notes;
        static const AVPixelFormat kFormats[] = {AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12};
        for (const std::string& name : encoderCandidates(opt)) {
            const AVCodec* codec = avcodec_find_encoder_by_name(name.c_str());
            if (!codec) {
                notes += "  " + name + ": not available in this build\n";
                continue;
            }
            for (AVPixelFormat pf : kFormats) {
                p.pf = pf;
                std::string why;
                bool ok = false;
                CodecPtr c = buildEncoder(codec, p);
                if (!c) {
                    why = "out of memory";
                } else {
                    const int r = avcodec_open2(c.get(), codec, nullptr);
                    if (r < 0) why = "cannot open (" + ffErr(r) + ")";
                    else ok = trialEncode(c.get(), &why);
                }
                if (ok) {
                    chosen = codec;
                    chosenPf = pf;
                    break;
                }
                notes += "  " + name + " [" + av_get_pix_fmt_name(pf) + "]: " + why + "\n";
            }
            if (chosen) break;
        }
        if (!notes.empty()) logf("Encoder candidates that were skipped:\n%s", notes.c_str());
        if (!chosen) {
            setError(err, "No usable H.264 encoder was found.\n" + notes);
            return false;
        }

        p.pf = chosenPf;
        pf_ = chosenPf;
        enc_ = buildEncoder(chosen, p);
        if (!enc_) {
            setError(err, "Out of memory");
            return false;
        }
        int r = avcodec_open2(enc_.get(), chosen, nullptr);
        if (r < 0) {
            setError(err, std::string("Cannot open the video encoder '") + chosen->name + "': " + ffErr(r));
            return false;
        }
        encoderName_ = chosen->name;
        hardware_ = isHardwareName(encoderName_);
        logf("Video encoder: %s (%s), %s, %lld kbit/s, keyframe every %d frames", encoderName_.c_str(),
             hardware_ ? "hardware" : "software", av_get_pix_fmt_name(pf_), static_cast<long long>(p.bitrate / 1000),
             p.gop);

        // ---- RGBA -> encoder pixel format, with the same colour matrix the video is tagged with ----
        sws_.reset(sws_getContext(encW_, encH_, AV_PIX_FMT_RGBA, encW_, encH_, pf_, SWS_BICUBIC | SWS_ACCURATE_RND,
                                  nullptr, nullptr, nullptr));
        if (!sws_) {
            setError(err, "Cannot convert RGB frames to the encoder's pixel format");
            return false;
        }
        if (sws_setColorspaceDetails(sws_.get(), sws_getCoefficients(SWS_CS_DEFAULT), 1,
                                     sws_getCoefficients(p.cs.swsCs), 0, 0, 1 << 16, 1 << 16) < 0) {
            logf("warning: could not set the output colour matrix; using the swscale default");
        }
        yuv_.reset(av_frame_alloc());
        pkt_.reset(av_packet_alloc());
        if (!yuv_ || !pkt_) {
            setError(err, "Out of memory");
            return false;
        }
        yuv_->format = pf_;
        yuv_->width = encW_;
        yuv_->height = encH_;
        yuv_->colorspace = p.cs.space;
        yuv_->color_primaries = p.cs.prim;
        yuv_->color_trc = p.cs.trc;
        yuv_->color_range = AVCOL_RANGE_MPEG;
        if (av_frame_get_buffer(yuv_.get(), 0) < 0) {
            setError(err, "Out of memory");
            return false;
        }

        // ---- output file ----
        AVFormatContext* raw = nullptr;
        r = avformat_alloc_output_context2(&raw, nullptr, "mp4", path.c_str());
        if (r < 0 || !raw) {
            setError(err, "Cannot create an MP4 writer: " + ffErr(r));
            return false;
        }
        oc_.reset(raw);

        vst_ = avformat_new_stream(oc_.get(), nullptr);
        if (!vst_) {
            setError(err, "Out of memory");
            return false;
        }
        r = avcodec_parameters_from_context(vst_->codecpar, enc_.get());
        if (r < 0) {
            setError(err, "Cannot set up the video stream: " + ffErr(r));
            return false;
        }
        vst_->time_base = enc_->time_base;
        vst_->avg_frame_rate = p.fr;
        vst_->sample_aspect_ratio = enc_->sample_aspect_ratio;

        // Rotation flag of the source, written unchanged (pixels are never rotated).
        if (vi.rotationDegrees != 0) {
            AVPacketSideData* sd = av_packet_side_data_new(&vst_->codecpar->coded_side_data,
                                                           &vst_->codecpar->nb_coded_side_data,
                                                           AV_PKT_DATA_DISPLAYMATRIX, sizeof(int32_t) * 9, 0);
            if (sd) {
                // av_display_rotation_set() takes CLOCKWISE degrees, whereas av_display_rotation_get()
                // (and ffprobe) report counter-clockwise ones. vi.rotationDegrees is clockwise.
                av_display_rotation_set(reinterpret_cast<int32_t*>(sd->data),
                                        static_cast<double>(vi.rotationDegrees));
            } else {
                logf("warning: could not store the rotation (%d degrees) in the output", vi.rotationDegrees);
            }
        }

        // Audio: first track, copied unchanged.
        const AVStream* sa = src.as();
        if (opt.copyAudio && sa) {
            const AVCodecID aid = sa->codecpar->codec_id;
            if (!audioCodecFitsMp4(aid) || avformat_query_codec(oc_->oformat, aid, FF_COMPLIANCE_NORMAL) == 0) {
                res.audioNote = std::string("The audio codec '") + avcodec_get_name(aid) +
                                "' is not supported inside MP4 files by common players, so the export has no audio";
                logf("warning: %s", res.audioNote.c_str());
            } else {
                ast_ = avformat_new_stream(oc_.get(), nullptr);
                if (!ast_) {
                    setError(err, "Out of memory");
                    return false;
                }
                r = avcodec_parameters_copy(ast_->codecpar, sa->codecpar);
                if (r < 0) {
                    setError(err, "Cannot copy the audio stream: " + ffErr(r));
                    return false;
                }
                ast_->codecpar->codec_tag = 0;
                ast_->time_base = sa->time_base;
                audioInTb_ = sa->time_base;
                audioOrigin_ = src.aOrigin;
            }
        }

        if (!(oc_->oformat->flags & AVFMT_NOFILE)) {
            r = avio_open(&oc_->pb, path.c_str(), AVIO_FLAG_WRITE);
            if (r < 0) {
                setError(err, "Cannot create the output file '" + path + "': " + ffErr(r));
                return false;
            }
            fileCreated_ = true;
        }
        r = avformat_write_header(oc_.get(), nullptr);
        if (r < 0) {
            headerFailed_ = true;
            setError(err, "Cannot start the MP4 file: " + ffErr(r));
            return false;
        }
        return true;
    }

    // rgba: the processed frame, width*4 bytes per row; pts in the source video time base.
    bool writeVideoFrame(const uint8_t* rgba, int64_t pts, std::string* err) {
        int r = av_frame_make_writable(yuv_.get());
        if (r < 0) {
            setError(err, "Out of memory");
            return false;
        }
        const uint8_t* srcData[4] = {rgba, nullptr, nullptr, nullptr};
        const int srcLinesize[4] = {srcStride_, 0, 0, 0};
        const int rows = sws_scale(sws_.get(), srcData, srcLinesize, 0, encH_, yuv_->data, yuv_->linesize);
        if (rows <= 0) {
            setError(err, "Colour conversion for the encoder failed");
            return false;
        }
        yuv_->pts = pts;
        r = avcodec_send_frame(enc_.get(), yuv_.get());
        if (r == AVERROR(EAGAIN)) {
            if (!drain(err)) return false;
            r = avcodec_send_frame(enc_.get(), yuv_.get());
        }
        if (r < 0) {
            setError(err, "Video encoding failed: " + ffErr(r));
            return false;
        }
        return drain(err);
    }

    // Copies one audio packet of the source into the output (timestamps shifted to the file start).
    bool writeAudioPacket(const AVPacket* in, std::string* why) {
        if (!ast_) return true;
        PacketPtr c(av_packet_clone(in));
        if (!c) {
            *why = "out of memory";
            return false;
        }
        if (c->pts != AV_NOPTS_VALUE) c->pts -= audioOrigin_;
        if (c->dts != AV_NOPTS_VALUE) c->dts -= audioOrigin_;
        av_packet_rescale_ts(c.get(), audioInTb_, ast_->time_base);
        c->stream_index = ast_->index;
        c->pos = -1;
        const int r = av_interleaved_write_frame(oc_.get(), c.get());
        if (r < 0) {
            *why = ffErr(r);
            return false;
        }
        return true;
    }

    bool finish(std::string* err) {
        int r = avcodec_send_frame(enc_.get(), nullptr);   // flush the encoder
        if (r < 0 && r != AVERROR_EOF) {
            setError(err, "Video encoding failed while finishing: " + ffErr(r));
            return false;
        }
        if (!drain(err)) return false;
        r = av_write_trailer(oc_.get());
        if (r < 0) {
            setError(err, "Cannot finish the MP4 file: " + ffErr(r));
            return false;
        }
        if (oc_->pb) {
            r = avio_closep(&oc_->pb);
            if (r < 0) {
                setError(err, "Cannot close the output file: " + ffErr(r));
                return false;
            }
        }
        return true;
    }

    bool hasAudio() const { return ast_ != nullptr; }
    bool fileCreated() const { return fileCreated_; }
    bool headerFailed() const { return headerFailed_; }
    bool isHardware() const { return hardware_; }
    const std::string& encoderName() const { return encoderName_; }

private:
    bool drain(std::string* err) {
        for (;;) {
            int r = avcodec_receive_packet(enc_.get(), pkt_.get());
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return true;
            if (r < 0) {
                setError(err, "Video encoding failed: " + ffErr(r));
                return false;
            }
            av_packet_rescale_ts(pkt_.get(), enc_->time_base, vst_->time_base);
            pkt_->stream_index = vst_->index;
            r = av_interleaved_write_frame(oc_.get(), pkt_.get());   // takes the packet's data
            if (r < 0) {
                setError(err, "Cannot write to the output file (is the disk full?): " + ffErr(r));
                return false;
            }
        }
    }

    OutFmtPtr oc_;
    CodecPtr enc_;
    SwsPtr sws_;
    AvFramePtr yuv_;
    PacketPtr pkt_;
    AVStream* vst_ = nullptr;
    AVStream* ast_ = nullptr;
    AVPixelFormat pf_ = AV_PIX_FMT_NONE;
    AVRational audioInTb_ = {1, 1000};
    int64_t audioOrigin_ = 0;
    int encW_ = 0;
    int encH_ = 0;
    int srcStride_ = 0;
    std::string encoderName_;
    bool hardware_ = false;
    bool fileCreated_ = false;
    bool headerFailed_ = false;
};

// ---------------------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------------------

struct ProcessorGuard {
    FrameProcessor& p;
    bool begun = false;
    ~ProcessorGuard() {
        if (begun) p.end();
    }
};

// Deletes the output file again unless the export finished (declared BEFORE the writer, so the
// writer has closed the file by the time this runs).
struct FileGuard {
    std::string path;
    bool armed = false;
    ~FileGuard() {
        if (armed) removeFileUtf8(path);
    }
};

void exportImpl(const std::string& inPath, const std::string& outPath, FrameProcessor& proc,
                const ExportOptions& opt, const ProgressFn& progress, const std::atomic<bool>* cancel,
                ExportResult& res) {
    auto fail = [&](const std::string& m) {
        res.ok = false;
        res.error = m;
        logf("Export failed: %s", m.c_str());
    };
    if (inPath == outPath) {
        fail("The output file must be different from the input file");
        return;
    }

    std::string err;
    VideoSource src;
    if (!src.open(inPath, &err)) {
        fail(err);
        return;
    }
    VideoSource::Impl& I = *src.internal();
    const VideoInfo info = src.info();

    ProcessorGuard pg{proc};
    if (!proc.begin(info, &err)) {
        fail(err.empty() ? std::string("The frame processor could not start") : err);
        return;
    }
    pg.begun = true;

    FileGuard fg;
    fg.path = outPath;
    Mp4Writer writer;
    ExportOptions o = opt;
    bool opened = writer.open(outPath, I, o, res, &err);
    fg.armed = writer.fileCreated();
    if (!opened && writer.headerFailed() && o.copyAudio && info.hasAudio) {
        // The MP4 muxer refused the audio track: retry with video only (the Android app does the same).
        logf("warning: retrying without audio (%s)", err.c_str());
        writer = Mp4Writer();   // closes the failed attempt
        o.copyAudio = false;
        res.audioNote = "The audio track could not be stored in the MP4 file, so the export has no audio";
        opened = writer.open(outPath, I, o, res, &err);
        fg.armed = writer.fileCreated();
    }
    if (!opened) {
        fail(err);
        return;
    }

    int audioErrors = 0;
    if (writer.hasAudio()) {
        I.audioTap = [&](AVPacket* p) {
            std::string why;
            if (!writer.writeAudioPacket(p, &why)) {
                if (++audioErrors <= 3) logf("warning: an audio packet could not be written (%s)", why.c_str());
            }
        };
    }

    const int64_t total = info.frameCount;
    int64_t done = 0;
    int64_t lastPts = INT64_MIN;
    bool eof = false;

    auto readInto = [&](Frame& f, bool* isEof) -> bool {
        const int rc = I.nextFrame(&err);
        if (rc < 0) return false;
        if (rc == 0) {
            *isEof = true;
            return true;
        }
        *isEof = false;
        if (!I.sizeMatches(I.frm.get(), &err)) return false;
        return I.toFrame(I.frm.get(), I.curRel, 0, true, f, &err);
    };

    // Sliding window prev / curr / next. At the ends the missing neighbour is curr itself.
    FramePtr prev, curr, next;
    curr = std::make_shared<Frame>();
    if (!readInto(*curr, &eof)) {
        fail(err);
        return;
    }
    if (eof) {
        fail("The video contains no decodable frames");
        return;
    }
    prev = curr;
    next = std::make_shared<Frame>();
    if (!readInto(*next, &eof)) {
        fail(err);
        return;
    }
    if (eof) next = curr;

    std::vector<uint8_t> out(static_cast<size_t>(info.width) * static_cast<size_t>(info.height) * 4u);

    for (;;) {
        if (cancel && cancel->load()) {
            res.ok = false;
            res.cancelled = true;
            logf("Export cancelled after %lld frames", static_cast<long long>(done));
            return;   // FileGuard deletes the partial file
        }
        if (!proc.process(*prev, *curr, *next, out.data(), &err)) {
            fail(err.empty() ? std::string("The frame processor failed") : err);
            return;
        }
        int64_t pts = curr->srcPts;
        if (pts <= lastPts) pts = lastPts + 1;   // the encoder needs strictly increasing timestamps
        lastPts = pts;
        if (!writer.writeVideoFrame(out.data(), pts, &err)) {
            fail(err);
            return;
        }
        ++done;
        if (progress) progress(done, total);

        if (next == curr) break;   // that was the last frame

        FramePtr recycle = (prev != curr) ? prev : FramePtr();   // oldest frame's buffers are free again
        prev = curr;
        curr = next;
        FramePtr buf = recycle ? recycle : std::make_shared<Frame>();
        bool e2 = false;
        if (!readInto(*buf, &e2)) {
            fail(err);
            return;
        }
        next = e2 ? curr : buf;
    }

    if (!writer.finish(&err)) {
        fail(err);
        return;
    }
    fg.armed = false;   // the finished file stays

    res.ok = true;
    res.framesWritten = done;
    res.encoder = writer.encoderName();
    res.hardwareEncoder = writer.isHardware();
    res.audioCopied = writer.hasAudio() && audioErrors == 0;
    if (writer.hasAudio() && audioErrors > 0) {
        res.audioNote = "Some audio packets could not be written (" + std::to_string(audioErrors) + ")";
    }
    if (total > 0 && done != total) {
        logf("note: wrote %lld frames, the container announced %lld", static_cast<long long>(done),
             static_cast<long long>(total));
    }
    logf("Export finished: %lld frames, encoder %s, audio %s", static_cast<long long>(done), res.encoder.c_str(),
         res.audioCopied ? "copied" : (res.audioNote.empty() ? "none" : "not copied"));
}

}  // namespace

// ---------------------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------------------

void setVideoLogSink(VideoLogSink sink) {
    ensureInit();
    std::lock_guard<std::mutex> lock(gSinkMutex);
    gSink = std::move(sink);
}

ExportResult exportVideo(const std::string& inPath, const std::string& outPath, FrameProcessor& processor,
                         const ExportOptions& options, const ProgressFn& progress,
                         const std::atomic<bool>* cancel) {
    ensureInit();
    ExportResult res;
    try {
        exportImpl(inPath, outPath, processor, options, progress, cancel, res);
    } catch (const std::exception& e) {
        res.ok = false;
        res.cancelled = false;
        res.error = std::string("Unexpected error during the export: ") + e.what();
        logf("Export failed: %s", res.error.c_str());
        removeFileUtf8(outPath);
    }
    return res;
}

}  // namespace ovb
