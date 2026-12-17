#!/usr/bin/env python3
"""OpenVectorBlur on a desktop / Google Colab.

video -> frames -> optical-flow vectors (the app's real C++ engine) -> blur (the app's real GLSL shaders)
      -> H.264 MP4 with the original audio.

Examples
    python colab/run_blur.py in.mp4 out.mp4                       # whole video, app defaults
    python colab/run_blur.py in.mp4 out.mp4 --amount 0.8 --max-side 1280
    python colab/run_blur.py in.mp4 preview.png --preview 120     # one frame (0-based): before | after
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


# --------------------------------------------------------------------------------------- flow harness
def build_harness(out):
    """Builds colab/harness.cpp around the REAL engine source (same approach as tools/flow-benchmark/build_harness.sh)."""
    engine = os.path.join(REPO, "app", "src", "main", "cpp", "optical_flow_engine.cpp")
    javac = shutil.which("javac")
    if not javac:
        sys.exit("javac not found (needed only for jni.h). Install it: apt-get install -y default-jdk-headless")
    jh = os.environ.get("JAVA_HOME") or os.path.dirname(os.path.dirname(os.path.realpath(javac)))
    try:
        ocv = subprocess.check_output(["pkg-config", "--cflags", "--libs", "opencv4"], text=True).split()
    except Exception:
        ocv = ["-I/usr/include/opencv4", "-lopencv_core", "-lopencv_imgproc", "-lopencv_video", "-lopencv_imgcodecs"]
    cmd = ["g++", "-O2", "-std=c++17", f'-DENGINE_CPP="{engine}"', f"-I{jh}/include", f"-I{jh}/include/linux",
           os.path.join(HERE, "harness.cpp"), "-o", out] + ocv + ["-lpthread"]
    print("building flow harness ...", flush=True)
    run(cmd)


# --------------------------------------------------------------------------------------- video helpers
def probe_fps(video):
    j = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,r_frame_rate",
         "-of", "json", video], text=True))["streams"][0]
    for key in ("avg_frame_rate", "r_frame_rate"):
        num, _, den = j.get(key, "0/0").partition("/")
        if float(num or 0) > 0 and float(den or 1) > 0:
            return f"{num}/{den or 1}"
    return "30/1"


def extract_frames(video, fdir, max_side, limit=None):
    """Frames go to f00001.png ... (rotation metadata is applied by ffmpeg, so frames are upright)."""
    os.makedirs(fdir, exist_ok=True)
    for old in glob.glob(os.path.join(fdir, "f*.png")):      # stale frames from an earlier run would be miscounted
        os.remove(old)
    vf = []
    if max_side:
        m = int(max_side)
        vf.append(f"scale='if(gt(iw,ih),min({m},iw),-2)':'if(gt(iw,ih),-2,min({m},ih))'")
    vf.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")          # H.264 yuv420p needs even sizes
    base = ["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vf", ",".join(vf)]
    if limit:
        base += ["-frames:v", str(limit)]
    tail = ["-start_number", "1", os.path.join(fdir, "f%05d.png")]
    # keep every source frame (no dropping / duplicating): newer ffmpeg uses -fps_mode, older uses -vsync
    if subprocess.run(base + ["-fps_mode", "passthrough"] + tail, stderr=subprocess.DEVNULL).returncode != 0:
        run(base + ["-vsync", "0"] + tail)
    n = len(glob.glob(os.path.join(fdir, "f[0-9]*.png")))
    if n < 1:
        sys.exit("no frames could be extracted from the video")
    # the flow engine needs a previous and a next frame: repeat the first and last frame at the ends
    shutil.copyfile(os.path.join(fdir, "f00001.png"), os.path.join(fdir, "f00000.png"))
    shutil.copyfile(os.path.join(fdir, f"f{n:05d}.png"), os.path.join(fdir, f"f{n + 1:05d}.png"))
    return n


def mux_audio(video_only, source, out):
    base = ["ffmpeg", "-y", "-loglevel", "error", "-i", video_only, "-i", source,
            "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy"]
    if subprocess.run(base + ["-c:a", "copy", "-shortest", out], stderr=subprocess.DEVNULL).returncode != 0:
        run(base + ["-c:a", "aac", "-b:a", "192k", "-shortest", out])   # audio codec not allowed in MP4: re-encode


# --------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("output", help="output .mp4 (or .png with --preview)")
    ap.add_argument("--amount", type=float, default=0.5, help="Blur Amount 0-1.5 (default 0.5)")
    ap.add_argument("--sens", type=float, default=0.75, help="Sensitivity 0-1 (default 0.75)")
    ap.add_argument("--samples", type=int, default=16, help="Samples 8-32 (default 16)")
    ap.add_argument("--overlay", type=int, default=1, choices=[0, 1], help="Overlay tracking (default on)")
    ap.add_argument("--fine", type=int, default=1, choices=[0, 1], help="Fine detail (default on)")
    ap.add_argument("--fast", type=int, default=1, choices=[0, 1], help="Fast motion (default on)")
    ap.add_argument("--smooth", type=int, default=1, choices=[0, 1], help="Smooth look (default on, like the app)")
    ap.add_argument("--max-side", type=int, default=0, help="downscale so the longest side is at most this (0 = keep)")
    ap.add_argument("--crf", type=int, default=18, help="H.264 quality, lower = better (default 18)")
    ap.add_argument("--preview", type=int, default=None, metavar="FRAME", help="render one frame (0-based) as before|after PNG")
    ap.add_argument("--chunk", type=int, default=24, help="frames per flow batch (default 24)")
    ap.add_argument("--work", default=None, help="scratch folder (default: a temp folder)")
    ap.add_argument("--keep", action="store_true", help="keep the scratch folder")
    a = ap.parse_args()

    if not os.path.isfile(a.video):
        sys.exit(f"video not found: {a.video}")
    work = a.work or tempfile.mkdtemp(prefix="ovb_")
    os.makedirs(work, exist_ok=True)
    harness = os.path.join(work, "harness")
    if not os.path.exists(harness):
        build_harness(harness)

    # the real shaders, headless (uses the GPU if the EGL driver exposes one, otherwise Mesa software GL)
    sys.path.insert(0, os.path.join(REPO, "tools", "flow-benchmark"))
    dev = os.environ.get("OVB_EGL_DEVICE")        # set by the notebook's GPU cell: pick this EGL device (the NVIDIA GPU)
    if dev not in (None, ""):
        import moderngl
        _create = moderngl.create_standalone_context
        moderngl.create_standalone_context = lambda *p, **k: _create(*p, **{**k, "device_index": int(dev)})
    import shader_render as SR

    def _vao(prog):
        # Some drivers (NVIDIA) drop attributes a shader never uses (the tile-max pass ignores aTexCoord): pad that slot.
        try:
            return SR.ctx.vertex_array(prog, [(SR.vbo, "2f 2f", "aPosition", "aTexCoord")])
        except KeyError:
            return SR.ctx.vertex_array(prog, [(SR.vbo, "2f 2x4", "aPosition")])
    SR.vao = _vao
    print("GL renderer:", SR.ctx.info.get("GL_RENDERER"), flush=True)

    t0 = time.time()
    fdir, vdir = os.path.join(work, "frames"), os.path.join(work, "vec")
    os.makedirs(vdir, exist_ok=True)
    limit = a.preview + 2 if a.preview is not None else None
    print("extracting frames ...", flush=True)
    n = extract_frames(a.video, fdir, a.max_side, limit)
    first = cv2.imread(os.path.join(fdir, "f00001.png"))
    h, w = first.shape[:2]
    fps = probe_fps(a.video)
    print(f"{n} frames, {w}x{h}, {fps} fps", flush=True)

    flags = [str(a.overlay), str(a.fine), "0", str(a.sens), str(a.fast), str(a.smooth)]

    def flow(s, e):
        run([harness, fdir, str(s), str(e), os.path.join(vdir, "v")] + flags, stdout=subprocess.DEVNULL)

    def blur_frame(k):
        rgb = cv2.cvtColor(cv2.imread(os.path.join(fdir, f"f{k:05d}.png")), cv2.COLOR_BGR2RGB)
        binp = os.path.join(vdir, f"v_{k:05d}.bin")
        vec = np.fromfile(binp, np.float32).reshape(h, w, 4)
        os.remove(binp)
        return rgb, np.ascontiguousarray(SR.blur(rgb, vec, a.amount, a.samples, bool(a.smooth)))

    # ---- preview: one frame, before | after
    if a.preview is not None:
        k = min(a.preview + 1, n)
        flow(k, k)
        rgb, out = blur_frame(k)
        cv2.imwrite(a.output, cv2.cvtColor(np.hstack([rgb, out]), cv2.COLOR_RGB2BGR))
        print(f"saved {a.output} (frame {k - 1}, left = original, right = blurred) in {time.time() - t0:.1f}s")
        if not a.keep and not a.work:
            shutil.rmtree(work, ignore_errors=True)
        return

    # ---- full video: flow in batches, blur each frame, stream it straight into the encoder
    silent = os.path.join(work, "video_only.mp4")
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps,
         "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", silent], stdin=subprocess.PIPE)
    done = 0
    try:
        for s in range(1, n + 1, a.chunk):
            e = min(s + a.chunk - 1, n)
            flow(s, e)
            for k in range(s, e + 1):
                _, out = blur_frame(k)
                enc.stdin.write(out.tobytes())
            for k in range(s, e):            # frame e is still needed as the "previous" frame of the next batch
                os.remove(os.path.join(fdir, f"f{k:05d}.png"))
            done = e
            el = time.time() - t0
            print(f"  {done}/{n} frames   {el:.0f}s elapsed   ~{el / done * (n - done):.0f}s left", flush=True)
        enc.stdin.close()
        if enc.wait() != 0:
            sys.exit("ffmpeg encoding failed")
    except BrokenPipeError:
        sys.exit("ffmpeg stopped unexpectedly")
    finally:
        if enc.stdin and not enc.stdin.closed:
            enc.stdin.close()

    mux_audio(silent, a.video, a.output)
    print(f"done: {a.output}  ({n} frames in {time.time() - t0:.0f}s)")
    if not a.keep and not a.work:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
