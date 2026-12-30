package com.openvectorblur

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES30 as GL
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.Semaphore
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Offline RSMB-style vector motion blur for video.
 *
 * Export pipeline per frame N: decode (MediaCodec -> SurfaceTexture -> RGBA) -> grayscale ->
 * NativeFlow bidirectional vectors -> GLES 3.2 blur of frame N only -> MediaCodec AVC + MediaMuxer.
 *
 * - Frame count, per-frame timestamps, width/height and rotation are preserved (no interpolation).
 * - All frames and vectors are kept in GL "bottom-up" row order so pixel rows, vector Y and UV agree.
 * - Motion vectors returned by NativeFlow are in pixels of the flow texture (as consumed by rsmb_vector_blur.frag).
 *
 * Diagnostics: every public entry point wraps its whole pipeline in try / catch (Throwable) / finally.
 * On failure the exact pipeline step and the full stack trace are sent to the `onLog` callback (and to
 * logcat under the tag "OpenVectorBlur"), all MediaCodec / EGL / GL resources are released, and the
 * failure is rethrown. A non-Exception Throwable (OutOfMemoryError, UnsatisfiedLinkError, ...) is
 * rethrown wrapped in a RuntimeException (original attached as `cause`) so that callers which only
 * `catch (e: Exception)` still get a clean, catchable failure instead of a process crash.
 *
 * Threading: all callbacks are invoked on the worker thread (Dispatchers.IO). Post to the UI thread
 * yourself (runOnUiThread / withContext(Dispatchers.Main)).
 */
object VideoBlurProcessor {

    private const val TAG = "OpenVectorBlur"

    private const val OVERLAP_STAGES = true   // flow of frame i + 1 runs while frame i is rendered / encoded

    /**
     * Live export preview throttle: emit when EITHER limit is reached, whichever comes first.
     * 80 ms = at most ~12 previews per second, so every frame is shown while the export runs at
     * up to ~12 fps (the old 250 ms showed only every 2nd frame at 4 fps) and the readback cost
     * stays bounded when it runs faster.
     */
    private const val PREVIEW_EVERY_N_FRAMES = 5
    private const val PREVIEW_MIN_INTERVAL_MS = 80L

    /** Longest edge (px) of the bitmaps delivered to `onFramePreview` during export. */
    private const val PREVIEW_MAX_DIM = 640

    /** Scrub preview: frames larger than this (long edge) are decoded pre-scaled on API 27+. */
    private const val SCRUB_SOURCE_MAX_DIM = 1920

    /** Scrub preview: how many frame steps we are willing to walk to find a frame different from `curr`. */
    private const val SCRUB_MAX_NEIGHBOUR_ATTEMPTS = 3

    private const val DECODER_STALL_TIMEOUT_MS = 15_000L

    @Volatile private var engineReady = false
    private val previewMutex = Mutex()

    /** Track motion behind static overlays (banners, text, translucent GUI); opaque overlays stay sharp. */
    @Volatile var overlayTracking = true

    /** Finer, slower optical flow for small fast detail (asphalt, grass, gravel). */
    @Volatile var fineDetail = true

    /** Block matching for objects that jump too far per frame. Disabled: it has no UI switch and stays off. */
    @Volatile var largeMotion = false

    /** Recover vectors for very fast motion (forward / zoom over ground, hard pans) that leaves the frame. */
    @Volatile var fastMotion = true

    /** Soft, NSMB-like blur: smoothed vectors and a plain average along them, no layering. */
    @Volatile var smoothLook = true

    /** Run the flow engine on smaller frames (automatic size). Same look, several times faster. */
    @Volatile var fastEngine = true

    private fun ensureEngine(log: DiagLog) {
        if (!engineReady) {
            synchronized(this) {
                if (!engineReady) {
                    log.d("Initialising NativeFlow engine...")
                    NativeFlow.initEngine()
                    engineReady = true
                    log.d("NativeFlow engine ready")
                }
            }
        }
        NativeFlow.configure(overlayTracking, fineDetail, largeMotion, fastMotion)
        NativeFlow.setSmoothVectors(smoothLook)
        NativeFlow.setEngineDownscale(if (fastEngine) 0 else 1)
        log.d(
            "Flow options: overlayTracking=$overlayTracking fineDetail=$fineDetail " +
                "largeMotion=$largeMotion fastMotion=$fastMotion smoothLook=$smoothLook fastEngine=$fastEngine"
        )
    }

    /**
     * Renders the whole video with motion blur into [outputFile] (H.264/MP4, original audio copied).
     *
     * @param onProgress    exact progress: [percent] 0..100 plus a status line such as
     *                      "Frame 42 / 120 (35%)". Invoked after every rendered frame.
     * @param onFramePreview a freshly allocated, upright ARGB_8888 bitmap (long edge <= 640 px) of the
     *                      frame the shader just rendered, read back with glReadPixels. Throttled to
     *                      roughly every 5th frame or every 250 ms. The callee owns the bitmap.
     * @param onLog         timestamped diagnostic lines (video info, FPS, color format, encoder start,
     *                      stack traces on failure).
     */
    suspend fun processVideo(
        context: Context,
        inputUri: Uri,
        outputFile: File,
        blurAmount: Float,
        sensitivity: Float,
        samples: Int,
        onProgress: (percent: Int, statusText: String) -> Unit = { _, _ -> },
        onFramePreview: (bitmap: Bitmap) -> Unit = {},
        onLog: (message: String) -> Unit = {}
    ): File = withContext(Dispatchers.IO) {
        val log = DiagLog(onLog)
        runProcess(
            context.applicationContext, inputUri, outputFile,
            blurAmount, sensitivity, samples,
            onProgress, onFramePreview, log
        ) { ensureActive() }
        outputFile
    }

    /**
     * Renders the blurred frame displayed at [positionMs]. Three consecutive frames around the
     * position (prev / curr / next) are fetched with MediaMetadataRetriever.OPTION_CLOSEST, converted to
     * software ARGB_8888, run through NativeFlow and blurred by the same GLES 3.2 shader / FBO that the
     * export uses. The returned bitmap is upright (MediaMetadataRetriever already applies rotation).
     */
    suspend fun renderSinglePreviewFrame(
        context: Context,
        videoUri: Uri,
        positionMs: Long,
        blurAmount: Float,
        sensitivity: Float,
        samples: Int,
        onLog: (message: String) -> Unit = {}
    ): Bitmap = previewMutex.withLock {
        withContext(Dispatchers.IO) {
            val log = DiagLog(onLog)
            renderPreview(
                context.applicationContext, videoUri, positionMs,
                blurAmount, sensitivity, samples, log
            ) { ensureActive() }
        }
    }

    // ---------------------------------------------------------------------------------------
    // Full video pipeline
    // ---------------------------------------------------------------------------------------

    private fun runProcess(
        context: Context,
        uri: Uri,
        outFile: File,
        blurAmount: Float,
        sensitivity: Float,
        samples: Int,
        onProgress: (Int, String) -> Unit,
        onFramePreview: (Bitmap) -> Unit,
        log: DiagLog,
        checkActive: () -> Unit
    ) {
        var step = "init"
        var frameNo = 0 // frames fully rendered + submitted to the encoder so far
        val startMs = SystemClock.elapsedRealtime()

        var audioExtractor: MediaExtractor? = null
        var audioFormat: MediaFormat? = null
        var encoder: Mp4Encoder? = null
        var egl: EglCore? = null
        var encSurface: EGLSurface? = null
        var quad: Quad? = null
        var decoder: FrameDecoder? = null
        var renderer: BlurRenderer? = null
        var previewReader: PreviewReader? = null
        var pipeline: FramePipeline? = null
        var success = false

        try {
            log.d("Export started: input=$uri output=${outFile.absolutePath}")
            log.d("Params: blur=$blurAmount sensitivity=$sensitivity samples=$samples")
            log.d(
                "Device: ${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE} " +
                    "(API ${Build.VERSION.SDK_INT}), ABIs=${Build.SUPPORTED_ABIS.joinToString()}"
            )

            step = "init NativeFlow engine"
            ensureEngine(log)

            step = "probe video (MediaExtractor)"
            val info = probe(context, uri, countFrames = true)
            val w = info.width
            val h = info.height
            logVideoInfo(log, info)

            step = "prepare output file"
            outFile.absoluteFile.parentFile?.mkdirs()
            if (outFile.exists()) outFile.delete()

            step = "open audio track"
            run {
                val ex = MediaExtractor()
                try {
                    ex.setDataSource(context, uri, null)
                    for (i in 0 until ex.trackCount) {
                        val f = ex.getTrackFormat(i)
                        if (f.getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true) {
                            ex.selectTrack(i)
                            audioExtractor = ex
                            audioFormat = f
                            log.d("Audio track #$i found, will be copied untouched: $f")
                            break
                        }
                    }
                    if (audioExtractor == null) log.d("No audio track; exporting video only")
                } catch (e: Exception) {
                    // No usable audio; continue with video only.
                    log.w("Audio extractor setup failed; exporting video only.\n${Log.getStackTraceString(e)}")
                }
                if (audioExtractor == null) runCatching { ex.release() }
            }

            step = "create AVC encoder + muxer"
            val enc = Mp4Encoder(outFile, w, h, info.fps, info.bitrate, info.rotation, audioFormat, log)
            encoder = enc

            step = "create EGL context"
            val core = EglCore(recordable = true, surfaceType = EGL14.EGL_WINDOW_BIT, log = log)
            egl = core

            step = "create encoder EGL window surface"
            val surf = core.createWindowSurface(enc.inputSurface)
            encSurface = surf
            core.makeCurrent(surf)
            logGlInfo(log, w, h)

            step = "create GL resources (quad, blur shader, decoder)"
            val q = Quad(); quad = q
            val dec = FrameDecoder(context, uri, info, q, -1L, log); decoder = dec
            val gridSize = NativeFlow.flowSize(w, h)               // what the engine will produce
            val fw = gridSize ushr 16
            val fh = gridSize and 0xFFFF
            log.d("Flow grid: ${fw}x$fh for a ${w}x$h video (engine size ${if (fw == w) "full" else "1/${"%.1f".format(Locale.US, w.toFloat() / fw)}"})")
            val rend = BlurRenderer(context, w, h, fw, fh, q); renderer = rend
            log.d("Blur shader (fullscreen.vert + rsmb_vector_blur.frag) compiled and linked")
            val reader = try {
                PreviewReader(w, h, PREVIEW_MAX_DIM)
            } catch (t: Throwable) {
                log.e("Live preview unavailable (could not create preview FBO); export continues without it", t)
                null
            }
            previewReader = reader
            if (reader != null) log.d("Live preview enabled: ${reader.outW}x${reader.outH}")
            // While frame i is rendered and encoded, the flow of frame i + 1 is computed on a worker
            // thread (see FramePipeline); that needs a second vector buffer, so only when it fits.
            val vectorBytes = fw.toLong() * fh * 16
            val overlap = OVERLAP_STAGES && Runtime.getRuntime().maxMemory() >= vectorBytes * 6
            log.d("Stage overlap (flow of the next frame during render/encode): ${if (overlap) "on" else "off"}")

            step = "decode first frames + optical flow of the first frame"
            val pipe = FramePipeline(
                w, h, fw, fh, overlap,
                decode = { f -> dec.readNext(f) },
                flow = { p, c, n, out ->
                    NativeFlow.computeBidirectionalVectors(p.gray, c.gray, n.gray, w, h, sensitivity, out)
                },
                onStep = { step = it }
            )
            pipeline = pipe
            pipe.begin()

            var total = when {
                info.frameCount > 0 -> info.frameCount
                info.durationUs > 0L -> max(1, (info.durationUs / 1_000_000.0 * info.fps).roundToInt())
                else -> 0
            }
            log.d("Frames to process: ${if (total > 0) total.toString() else "unknown"}")
            NativeFlow.timingReport()   // drop stage timings left over from preview runs

            var progressOk = reportProgress(onProgress, 0, progressText(0, total, 0), log)
            var previewEnabled = reader != null
            var framesSincePreview = 0
            var lastPreviewMs = 0L
            var renderMs = 0L

            while (true) {
                checkActive()
                val curr = pipe.curr
                val isLast = pipe.isLast

                pipe.startAhead()                       // flow of the next frame, in the background

                step = "GL render (rsmb_vector_blur.frag)"
                val t1 = SystemClock.elapsedRealtime()
                rend.draw(curr.rgba, pipe.vectors, blurAmount, samples)
                val t2 = SystemClock.elapsedRealtime()
                renderMs = t2 - t1
                if (frameNo == 0) drainGlErrors(log, "first frame render")

                // Live preview: read back what the shader just rendered, BEFORE eglSwapBuffers.
                framesSincePreview++
                if (reader != null && previewEnabled &&
                    (frameNo == 0 || isLast ||
                        framesSincePreview >= PREVIEW_EVERY_N_FRAMES ||
                        t2 - lastPreviewMs >= PREVIEW_MIN_INTERVAL_MS)
                ) {
                    step = "live preview readback (glReadPixels)"
                    try {
                        val bmp = reader.capture(info.rotation)
                        onFramePreview(bmp)
                    } catch (t: Throwable) {
                        if (t is CancellationException) throw t
                        // A preview problem must never break the export itself.
                        previewEnabled = false
                        log.e("Live preview disabled after failure at frame ${frameNo + 1}; export continues", t)
                        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                    }
                    framesSincePreview = 0
                    lastPreviewMs = SystemClock.elapsedRealtime()
                }

                step = "encode (present frame + drain encoder)"
                core.setPresentationTime(surf, curr.ptsUs * 1000L)
                core.swapBuffers(surf)
                enc.drain(false)

                frameNo++
                if (total in 1 until frameNo) {
                    log.w("Decoder produced more frames than the container reported ($total); extending total to $frameNo")
                    total = frameNo
                }
                val percent = when {
                    total > 0 -> ((frameNo * 100L) / total).toInt()
                    info.durationUs > 0L -> ((curr.ptsUs * 100L) / info.durationUs).toInt()
                    else -> 0
                }.coerceIn(0, 99) // 100 is only reported once the file is finalised
                if (progressOk) {
                    progressOk = reportProgress(onProgress, percent, progressText(frameNo, total, percent), log)
                }

                if (frameNo == 1 || frameNo % 30 == 0) {
                    val elapsed = max(1L, SystemClock.elapsedRealtime() - startMs)
                    log.d(
                        "Frame $frameNo / ${if (total > 0) total.toString() else "?"} " +
                            "(flow=${pipe.flowMs}ms, wait=${pipe.waitMs}ms, render=${renderMs}ms, decode=${pipe.decodeMs}ms, avg ${"%.1f".format(Locale.US, frameNo * 1000f / elapsed)} fps)"
                    )
                    val stages = NativeFlow.timingReport()
                    if (stages.isNotEmpty()) log.d("Flow stages (ms/frame): $stages")
                }

                if (isLast) break
                pipe.advance()                          // decode ahead, wait for the flow, next frame
            }

            step = "finalize video (drain encoder, end of stream)"
            if (progressOk) progressOk = reportProgress(onProgress, 99, "Finalizing (Frame $frameNo / $frameNo)", log)
            enc.drain(true)
            step = "copy audio track"
            audioExtractor?.let { enc.copyAudio(it) }
            success = true

            if (total != frameNo && info.frameCount > 0) {
                log.w("Container reported ${info.frameCount} video samples but $frameNo frames were rendered")
            }
            if (progressOk) reportProgress(onProgress, 100, progressText(frameNo, frameNo, 100), log)
            val seconds = (SystemClock.elapsedRealtime() - startMs) / 1000f
            log.d(
                "Export complete: $frameNo frames in ${"%.1f".format(Locale.US, seconds)} s " +
                    "(${"%.1f".format(Locale.US, frameNo / max(seconds, 0.001f))} fps avg)"
            )
        } catch (t: Throwable) {
            if (t is CancellationException) {
                log.d("Export cancelled during step '$step' after $frameNo rendered frame(s)")
                throw t
            }
            log.e(
                "EXPORT FAILED during step '$step' after $frameNo rendered frame(s): " +
                    "${t.javaClass.name}: ${t.message}",
                t
            )
            throw asException(t, "Export (step '$step')")
        } finally {
            releaseQuietly(log, "flow worker") { pipeline?.close() }
            releaseQuietly(log, "live preview reader") { previewReader?.release() }
            releaseQuietly(log, "blur renderer") { renderer?.release() }
            releaseQuietly(log, "frame decoder") { decoder?.release() }
            releaseQuietly(log, "quad") { quad?.release() }
            val e = egl
            if (e != null) {
                releaseQuietly(log, "encoder EGL surface") { encSurface?.let { e.destroySurface(it) } }
                releaseQuietly(log, "EGL core") { e.release() }
            }
            releaseQuietly(log, "encoder + muxer") { encoder?.release() }
            releaseQuietly(log, "audio extractor") { audioExtractor?.release() }
            if (!success) {
                runCatching { outFile.delete() }
                log.d("Export did not complete; partial output file deleted")
            }
            log.d("Export resources released")
        }
    }

    // ---------------------------------------------------------------------------------------
    // Single frame preview (3 frames via MediaMetadataRetriever -> NativeFlow -> GL FBO)
    // ---------------------------------------------------------------------------------------

    private fun renderPreview(
        context: Context,
        uri: Uri,
        positionMs: Long,
        blurAmount: Float,
        sensitivity: Float,
        samples: Int,
        log: DiagLog,
        checkActive: () -> Unit
    ): Bitmap {
        var step = "init"
        val startMs = SystemClock.elapsedRealtime()
        val retriever = MediaMetadataRetriever()
        val ownedBitmaps = ArrayList<Bitmap>(3)
        var egl: EglCore? = null
        var pbuffer: EGLSurface? = null
        var quad: Quad? = null
        var renderer: BlurRenderer? = null
        var target: OffscreenTarget? = null

        try {
            log.d("Preview requested: position=${positionMs}ms blur=$blurAmount sensitivity=$sensitivity samples=$samples")

            step = "init NativeFlow engine"
            ensureEngine(log)

            step = "probe video (MediaExtractor)"
            val info = probe(context, uri, countFrames = false)
            logVideoInfo(log, info)

            // frameStepMs = (1000 / fps) with a 16 ms floor; kept in microseconds for precision.
            val frameStepUs = max((1_000_000f / info.fps).toLong(), 16_000L)
            val targetUs = positionMs.coerceAtLeast(0L) * 1000L
            log.d(
                "Preview timing: fps=${"%.3f".format(Locale.US, info.fps)} frameStep=${frameStepUs / 1000}ms " +
                    "prev=${((targetUs - frameStepUs).coerceAtLeast(0L)) / 1000}ms curr=${targetUs / 1000}ms " +
                    "next=${(targetUs + frameStepUs) / 1000}ms"
            )

            step = "open MediaMetadataRetriever"
            retriever.setDataSource(context, uri)

            // Very large sources are decoded pre-scaled (API 27+) to keep the scrub preview fast and OOM-safe.
            val uprightW = if (info.rotation == 90 || info.rotation == 270) info.height else info.width
            val uprightH = if (info.rotation == 90 || info.rotation == 270) info.width else info.height
            val longEdge = max(uprightW, uprightH)
            var reqW = 0
            var reqH = 0
            if (longEdge > SCRUB_SOURCE_MAX_DIM && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                val s = SCRUB_SOURCE_MAX_DIM.toFloat() / longEdge.toFloat()
                reqW = max(2, (uprightW * s).roundToInt() and 1.inv())
                reqH = max(2, (uprightH * s).roundToInt() and 1.inv())
                log.d("Preview source ${uprightW}x$uprightH is large; requesting scaled frames ${reqW}x$reqH")
            }

            step = "grab current frame (MediaMetadataRetriever.OPTION_CLOSEST)"
            val currBmp = grabFrame(retriever, targetUs, reqW, reqH, log, "curr")
                ?: throw IllegalStateException("MediaMetadataRetriever returned no frame at $positionMs ms")
            ownedBitmaps.add(currBmp)
            checkActive()

            step = "grab previous frame"
            val prevBmp = grabNeighbour(retriever, targetUs, frameStepUs, -1, currBmp, reqW, reqH, log, "prev")
            if (prevBmp != null) ownedBitmaps.add(prevBmp)
            checkActive()

            step = "grab next frame"
            val nextBmp = grabNeighbour(retriever, targetUs, frameStepUs, +1, currBmp, reqW, reqH, log, "next")
            if (nextBmp != null) ownedBitmaps.add(nextBmp)
            checkActive()

            val w = currBmp.width
            val h = currBmp.height
            log.d("Preview frames ready: ${w}x$h software ARGB_8888 (prev distinct=${prevBmp != null}, next distinct=${nextBmp != null})")

            step = "extract pixels (software ARGB_8888 -> RGBA + grayscale)"
            val px = IntArray(w * h)
            val currFrame = VideoFrame(w, h)
            fillFrameFromBitmap(currBmp, currFrame, px)
            val prevFrame = if (prevBmp != null) VideoFrame(w, h).also { fillFrameFromBitmap(prevBmp, it, px) } else currFrame
            val nextFrame = if (nextBmp != null) VideoFrame(w, h).also { fillFrameFromBitmap(nextBmp, it, px) } else currFrame
            checkActive()

            step = "create EGL context"
            val core = EglCore(recordable = false, surfaceType = EGL14.EGL_PBUFFER_BIT, log = log)
            egl = core
            step = "create pbuffer surface"
            val surf = core.createPbufferSurface(1, 1) // rendering goes to the FBO below
            pbuffer = surf
            core.makeCurrent(surf)
            logGlInfo(log, w, h)

            step = "create GL resources (quad, blur shader, FBO)"
            val q = Quad(); quad = q
            val gridSize = NativeFlow.flowSize(w, h)
            val fw = gridSize ushr 16
            val fh = gridSize and 0xFFFF
            val rend = BlurRenderer(context, w, h, fw, fh, q); renderer = rend
            val tgt = OffscreenTarget(w, h); target = tgt
            checkActive()

            step = "optical flow (NativeFlow.computeBidirectionalVectors)"
            val vectors = FloatArray(fw * fh * 4)
            val t0 = SystemClock.elapsedRealtime()
            NativeFlow.computeBidirectionalVectors(prevFrame.gray, currFrame.gray, nextFrame.gray, w, h, sensitivity, vectors)
            val flowMs = SystemClock.elapsedRealtime() - t0
            checkActive()

            step = "GL render (rsmb_vector_blur.frag -> FBO)"
            rend.draw(currFrame.rgba, vectors, blurAmount, samples, tgt)

            step = "glReadPixels"
            val readBuf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
            tgt.readPixels(readBuf)
            drainGlErrors(log, "preview render + readback")

            step = "build preview bitmap"
            val result = bottomUpRgbaToBitmap(readBuf, w, h)
            log.d(
                "Preview rendered: ${w}x$h at ${positionMs}ms (flow=${flowMs}ms, total=${SystemClock.elapsedRealtime() - startMs}ms)"
            )
            return result
        } catch (t: Throwable) {
            if (t is CancellationException) throw t
            log.e(
                "PREVIEW FAILED during step '$step' at ${positionMs}ms: ${t.javaClass.name}: ${t.message}",
                t
            )
            throw asException(t, "Preview (step '$step')")
        } finally {
            releaseQuietly(log, "preview FBO") { target?.release() }
            releaseQuietly(log, "preview blur renderer") { renderer?.release() }
            releaseQuietly(log, "preview quad") { quad?.release() }
            val e = egl
            if (e != null) {
                releaseQuietly(log, "preview pbuffer surface") { pbuffer?.let { e.destroySurface(it) } }
                releaseQuietly(log, "preview EGL core") { e.release() }
            }
            releaseQuietly(log, "MediaMetadataRetriever") { retriever.release() }
            for (b in ownedBitmaps) {
                if (!b.isRecycled) runCatching { b.recycle() }
            }
        }
    }

    /**
     * Fetches the frame closest to [timeUs] and immediately converts it to a software ARGB_8888 bitmap
     * (MediaMetadataRetriever can hand out HARDWARE bitmaps whose pixels cannot be read).
     */
    private fun grabFrame(
        retriever: MediaMetadataRetriever,
        timeUs: Long,
        scaledW: Int,
        scaledH: Int,
        log: DiagLog,
        label: String
    ): Bitmap? {
        val t = timeUs.coerceAtLeast(0L)
        val raw: Bitmap = (
            if (scaledW > 0 && scaledH > 0 && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                retriever.getScaledFrameAtTime(t, MediaMetadataRetriever.OPTION_CLOSEST, scaledW, scaledH)
            } else {
                retriever.getFrameAtTime(t, MediaMetadataRetriever.OPTION_CLOSEST)
            }
            ) ?: run {
            log.w("MediaMetadataRetriever returned null for $label frame at ${t / 1000}ms")
            return null
        }
        try {
            log.d("Grabbed $label frame @${t / 1000}ms: ${raw.width}x${raw.height} config=${raw.config}")
            return raw.copy(Bitmap.Config.ARGB_8888, false)
                ?: throw IllegalStateException(
                    "Bitmap.copy(ARGB_8888) returned null for $label frame (source config=${raw.config}, ${raw.width}x${raw.height})"
                )
        } finally {
            if (!raw.isRecycled) raw.recycle()
        }
    }

    /**
     * Finds the frame one step [direction] (-1 / +1) away from [centreUs]. If OPTION_CLOSEST snaps back to
     * the very same frame as [reference] (scrub position between two frames), walks further out, up to
     * [SCRUB_MAX_NEIGHBOUR_ATTEMPTS] steps. Returns null when there is no distinct neighbour (start / end
     * of the video, or a static scene), in which case the caller reuses the current frame (zero motion).
     */
    private fun grabNeighbour(
        retriever: MediaMetadataRetriever,
        centreUs: Long,
        stepUs: Long,
        direction: Int,
        reference: Bitmap,
        scaledW: Int,
        scaledH: Int,
        log: DiagLog,
        label: String
    ): Bitmap? {
        for (attempt in 1..SCRUB_MAX_NEIGHBOUR_ATTEMPTS) {
            val rawT = centreUs + direction.toLong() * attempt * stepUs
            val b = grabFrame(retriever, rawT.coerceAtLeast(0L), scaledW, scaledH, log, label) ?: continue
            var candidate = b
            if (candidate.width != reference.width || candidate.height != reference.height) {
                val resized = Bitmap.createScaledBitmap(candidate, reference.width, reference.height, true)
                if (resized !== candidate) candidate.recycle()
                candidate = resized
            }
            if (!candidate.sameAs(reference)) return candidate
            candidate.recycle()
            if (rawT <= 0L) break // nothing earlier than the first frame
        }
        log.d("No distinct $label frame found; using the current frame (zero motion on that side)")
        return null
    }

    /**
     * Converts a top-down software bitmap into the pipeline's GL bottom-up layout:
     * RGBA bytes (alpha forced to 255) plus Rec.601 luma, using the same integer formula as the decoder.
     */
    private fun fillFrameFromBitmap(bmp: Bitmap, dst: VideoFrame, px: IntArray) {
        val w = bmp.width
        val h = bmp.height
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        val rgba = dst.rgba
        val gray = dst.gray
        val row = ByteArray(w * 4)
        rgba.clear()
        for (y in 0 until h) {
            val dstRow = h - 1 - y
            val src = y * w
            val grayBase = dstRow * w
            var o = 0
            for (x in 0 until w) {
                val c = px[src + x]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF
                row[o] = r.toByte()
                row[o + 1] = g.toByte()
                row[o + 2] = b.toByte()
                row[o + 3] = 0xFF.toByte()
                gray[grayBase + x] = ((77 * r + 150 * g + 29 * b) shr 8).toByte()
                o += 4
            }
            rgba.position(dstRow * w * 4)
            rgba.put(row)
        }
        rgba.position(0)
    }

    // ---------------------------------------------------------------------------------------
    // Small shared helpers
    // ---------------------------------------------------------------------------------------

    private fun progressText(done: Int, total: Int, percent: Int): String =
        if (total > 0) "Frame $done / $total ($percent%)" else "Frame $done ($percent%)"

    /** Returns false if the callback threw (it is then not called again for this run). */
    private fun reportProgress(cb: (Int, String) -> Unit, percent: Int, text: String, log: DiagLog): Boolean =
        try {
            cb(percent, text)
            true
        } catch (t: Throwable) {
            if (t is CancellationException) throw t
            log.e("onProgress callback threw; further progress updates are disabled", t)
            false
        }

    private fun releaseQuietly(log: DiagLog, what: String, block: () -> Unit) {
        try {
            block()
        } catch (t: Throwable) {
            log.w("Releasing $what failed:\n${Log.getStackTraceString(t)}")
        }
    }

    private fun asException(t: Throwable, what: String): Exception =
        if (t is Exception) t else RuntimeException("$what failed: ${t.javaClass.simpleName}: ${t.message}", t)

    private fun logGlInfo(log: DiagLog, w: Int, h: Int) {
        val maxTex = IntArray(1)
        GL.glGetIntegerv(GL.GL_MAX_TEXTURE_SIZE, maxTex, 0)
        log.d(
            "GL: vendor=${GL.glGetString(GL.GL_VENDOR)}, renderer=${GL.glGetString(GL.GL_RENDERER)}, " +
                "version=${GL.glGetString(GL.GL_VERSION)}, GLSL=${GL.glGetString(GL.GL_SHADING_LANGUAGE_VERSION)}, " +
                "maxTextureSize=${maxTex[0]}"
        )
        if (maxTex[0] > 0) {
            check(max(w, h) <= maxTex[0]) {
                "Frame ${w}x$h exceeds this GPU's maximum texture size (${maxTex[0]})"
            }
        }
    }

    /** Drains and logs pending GL errors. Returns true if there was at least one. */
    private fun drainGlErrors(log: DiagLog?, where: String): Boolean {
        var any = false
        var guard = 0
        while (guard++ < 16) {
            val e = GL.glGetError()
            if (e == GL.GL_NO_ERROR) break
            any = true
            log?.w("GL error 0x${Integer.toHexString(e)} after $where")
        }
        return any
    }

    /** Bottom-up RGBA bytes (GL readback order) -> top-down software ARGB_8888 bitmap. */
    private fun bottomUpRgbaToBitmap(src: ByteBuffer, w: Int, h: Int): Bitmap {
        val rowBytes = w * 4
        val out = ByteBuffer.allocate(w * h * 4)
        val row = ByteArray(rowBytes)
        for (y in 0 until h) {
            src.position((h - 1 - y) * rowBytes)
            src.get(row, 0, rowBytes)
            out.put(row)
        }
        out.position(0)
        src.position(0)
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.copyPixelsFromBuffer(out)
        bmp.setHasAlpha(false)
        return bmp
    }

    private fun rotateBitmap(bmp: Bitmap, degrees: Int): Bitmap {
        if (degrees % 360 == 0) return bmp
        val m = Matrix().apply { postRotate(degrees.toFloat()) }
        val rotated = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        if (rotated !== bmp) bmp.recycle()
        return rotated
    }

    // ---------------------------------------------------------------------------------------
    // Probing
    // ---------------------------------------------------------------------------------------

    private class VideoInfo(
        val trackIndex: Int,
        val mime: String,
        val width: Int,
        val height: Int,
        val rotation: Int,
        val fps: Float,
        val bitrate: Int,
        val durationUs: Long,
        /** Exact number of video samples in the container (0 if not counted). */
        val frameCount: Int,
        val colorDump: String,
        val formatDump: String
    )

    private class SampleScan(val fps: Float?, val count: Int)

    private fun probe(context: Context, uri: Uri, countFrames: Boolean): VideoInfo {
        val ex = MediaExtractor()
        try {
            ex.setDataSource(context, uri, null)
            var track = -1
            var found: MediaFormat? = null
            for (i in 0 until ex.trackCount) {
                val f = ex.getTrackFormat(i)
                if (f.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) {
                    track = i
                    found = f
                    break
                }
            }
            val format = found ?: throw IllegalArgumentException("No video track found in $uri")
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val width = format.getInteger(MediaFormat.KEY_WIDTH)
            val height = format.getInteger(MediaFormat.KEY_HEIGHT)

            ex.selectTrack(track)
            val scan = scanSamples(ex, countFrames)
            val fps = (scan.fps ?: format.frameRateOrNull() ?: 30f).let { if (it > 0f) it else 30f }

            var rotation: Int? = null
            val retriever = MediaMetadataRetriever()
            try {
                retriever.setDataSource(context, uri)
                rotation = retriever
                    .extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)
                    ?.toIntOrNull()
            } catch (e: Exception) {
                // fall through to the format value
            } finally {
                runCatching { retriever.release() }
            }
            val rot = rotation
                ?: if (format.containsKey("rotation-degrees")) format.getInteger("rotation-degrees") else 0

            val bitrate = if (format.containsKey(MediaFormat.KEY_BIT_RATE)) {
                format.getInteger(MediaFormat.KEY_BIT_RATE)
            } else {
                (width.toLong() * height * fps * 0.1f).toLong().coerceIn(1_000_000L, 100_000_000L).toInt()
            }
            val duration = if (format.containsKey(MediaFormat.KEY_DURATION)) {
                format.getLong(MediaFormat.KEY_DURATION)
            } else 0L

            return VideoInfo(
                track, mime, width, height, ((rot % 360) + 360) % 360, fps, bitrate, duration,
                scan.count, describeColor(format), format.toString()
            )
        } finally {
            runCatching { ex.release() }
        }
    }

    private fun logVideoInfo(log: DiagLog, info: VideoInfo) {
        val swap = info.rotation == 90 || info.rotation == 270
        log.d(
            "Video: ${info.width}x${info.height} coded (${if (swap) "${info.height}x${info.width}" else "${info.width}x${info.height}"} " +
                "upright), rotation=${info.rotation} deg, mime=${info.mime}"
        )
        log.d(
            "Detected FPS: ${"%.3f".format(Locale.US, info.fps)}, duration=${info.durationUs / 1000} ms, " +
                "source bitrate=${info.bitrate} bps, video samples=${if (info.frameCount > 0) info.frameCount.toString() else "not counted"}"
        )
        log.d("Source color info: ${info.colorDump}")
        log.d("Source track format: ${info.formatDump}")
    }

    private fun describeColor(format: MediaFormat): String {
        fun intKey(k: String): String =
            if (!format.containsKey(k)) "unspecified" else try {
                format.getInteger(k).toString()
            } catch (e: Exception) {
                "?"
            }
        val colorFormat = if (format.containsKey(MediaFormat.KEY_COLOR_FORMAT)) {
            try {
                "0x" + Integer.toHexString(format.getInteger(MediaFormat.KEY_COLOR_FORMAT))
            } catch (e: Exception) {
                "?"
            }
        } else "unspecified (decoded straight to a Surface)"
        return "colorFormat=$colorFormat, colorStandard=${intKey("color-standard")}, " +
            "colorRange=${intKey("color-range")}, colorTransfer=${intKey("color-transfer")}"
    }

    private fun MediaFormat.frameRateOrNull(): Float? {
        if (!containsKey(MediaFormat.KEY_FRAME_RATE)) return null
        return try {
            getInteger(MediaFormat.KEY_FRAME_RATE).toFloat()
        } catch (e: Exception) {
            try { getFloat(MediaFormat.KEY_FRAME_RATE) } catch (e2: Exception) { null }
        }
    }

    /**
     * Walks the selected track's samples (track must already be selected). The average frame rate is
     * estimated from the first 120 sample timestamps; with [countAll] every sample is counted, which
     * gives the exact frame total used for exact progress percentages.
     */
    private fun scanSamples(ex: MediaExtractor, countAll: Boolean): SampleScan {
        val firstTimes = ArrayList<Long>(120)
        var count = 0
        while (true) {
            val t = ex.sampleTime
            if (t < 0) break
            count++
            if (firstTimes.size < 120) firstTimes.add(t) else if (!countAll) break
            if (!ex.advance()) break
        }
        var fps: Float? = null
        if (firstTimes.size >= 2) {
            firstTimes.sort()
            val span = firstTimes.last() - firstTimes.first()
            if (span > 0L) fps = (firstTimes.size - 1) * 1_000_000f / span
        }
        return SampleScan(fps, count)
    }

    // ---------------------------------------------------------------------------------------
    // Frame container
    // ---------------------------------------------------------------------------------------

    private class VideoFrame(width: Int, height: Int) {
        val rgba: ByteBuffer = ByteBuffer.allocateDirect(width * height * 4).order(ByteOrder.nativeOrder())
        val gray = ByteArray(width * height)
        var ptsUs = 0L
    }

    /**
     * The frame window and the optical-flow scheduling of the export loop.
     *
     * [curr] is the frame being rendered and [vectors] its flow. Flow is CPU work, rendering and
     * encoding are GPU / codec work, so the flow of the following frame is started on a worker
     * thread ([startAhead]) before the current frame is rendered, and [advance] decodes one more
     * frame and collects the result. Frame i gets exactly the flow of (i - 1, i, i + 1); the first
     * frame uses itself as its previous frame and the last one as its next (as before).
     * All GL work (decode, render, encode) stays on the calling thread.
     */
    private class FramePipeline(
        private val w: Int,
        private val h: Int,
        private val flowW: Int,         // grid of the vectors (the engine may work on smaller frames)
        private val flowH: Int,
        overlap: Boolean,
        private val decode: (VideoFrame) -> Boolean,
        private val flow: (prev: VideoFrame, curr: VideoFrame, next: VideoFrame, out: FloatArray) -> Unit,
        private val onStep: (String) -> Unit = {}
    ) {
        var curr: VideoFrame = VideoFrame(w, h)
            private set
        var vectors = FloatArray(flowW * flowH * 4)
            private set
        private var spare: FloatArray = vectors
        private var nxt: VideoFrame? = null     // frame i + 1
        private var nxt2: VideoFrame? = null    // frame i + 2
        private val pool = java.util.ArrayDeque<VideoFrame>()
        private var exec: ExecutorService? = null
        private var pending: Future<*>? = null
        private val bgFlowMs = AtomicLong(0)

        /** Duration of the last flow computation (on the worker when overlapping). */
        var flowMs = 0L
            private set
        /** How long the loop had to wait for that flow after rendering (0 = fully hidden). */
        var waitMs = 0L
            private set
        var decodeMs = 0L
            private set

        init {
            if (overlap) {
                try { spare = FloatArray(flowW * flowH * 4) } catch (e: OutOfMemoryError) { spare = vectors }
            }
        }

        private val overlapping get() = spare !== vectors

        val isLast: Boolean get() = nxt == null

        private fun decodeInto(): VideoFrame? {
            val f = pool.pollFirst() ?: VideoFrame(w, h)
            return if (decode(f)) f else { pool.addFirst(f); null }
        }

        /** Decodes the first frames and computes the flow of frame 0. */
        fun begin() {
            if (!decode(curr)) throw IllegalStateException("Video contains no decodable frames")
            nxt = decodeInto()
            nxt2 = if (nxt != null) decodeInto() else null
            onStep("optical flow (NativeFlow.computeBidirectionalVectors)")
            val t = SystemClock.elapsedRealtime()
            flow(curr, curr, nxt ?: curr, vectors)
            flowMs = SystemClock.elapsedRealtime() - t
        }

        /** Starts the flow of frame i + 1 in the background (no-op on the last frame / without overlap). */
        fun startAhead() {
            val following = nxt ?: return
            if (!overlapping) return
            val before = curr
            val after = nxt2 ?: following
            val out = spare
            val ex = exec ?: Executors.newSingleThreadExecutor { r ->
                Thread(r, "ovb-flow").also { it.isDaemon = true }
            }.also { exec = it }
            pending = ex.submit {
                val t = SystemClock.elapsedRealtime()
                flow(before, following, after, out)
                bgFlowMs.set(SystemClock.elapsedRealtime() - t)
            }
        }

        /** Call after the current frame is rendered and encoded; moves on to frame i + 1. */
        fun advance() {
            val following = nxt ?: throw IllegalStateException("advance() after the last frame")
            onStep("decode next frame")
            val tDec = SystemClock.elapsedRealtime()
            val ahead = if (nxt2 != null) decodeInto() else null      // frame i + 3, while the flow runs
            decodeMs = SystemClock.elapsedRealtime() - tDec

            onStep("optical flow (NativeFlow.computeBidirectionalVectors)")
            val job = pending
            if (job != null) {
                pending = null
                val tWait = SystemClock.elapsedRealtime()
                try {
                    job.get()
                } catch (e: ExecutionException) {
                    throw e.cause ?: e
                }
                waitMs = SystemClock.elapsedRealtime() - tWait
                flowMs = bgFlowMs.get()
                val done = spare; spare = vectors; vectors = done
            } else {
                waitMs = 0L
                val t = SystemClock.elapsedRealtime()
                flow(curr, following, nxt2 ?: following, vectors)      // the render of curr is done
                flowMs = SystemClock.elapsedRealtime() - t
            }

            pool.addLast(curr)          // its gray was used by the flow above, its rgba by the render
            curr = following
            nxt = nxt2
            nxt2 = ahead
        }

        fun close() {
            exec?.shutdownNow()
            exec = null
            pending = null
        }
    }

    // ---------------------------------------------------------------------------------------
    // GL helpers
    // ---------------------------------------------------------------------------------------

    private const val OES_FRAG = """#version 320 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform samplerExternalOES uOes;
uniform mat4 uSTMatrix;
void main() {
    vec2 uv = (uSTMatrix * vec4(vUv, 0.0, 1.0)).xy;
    fragColor = vec4(texture(uOes, uv).rgb, 1.0);
}
"""

    private fun readAsset(context: Context, name: String): String =
        context.assets.open(name).bufferedReader().use { it.readText() }

    private fun compileShader(type: Int, src: String): Int {
        val s = GL.glCreateShader(type)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        val st = IntArray(1)
        GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS, st, 0)
        if (st[0] == 0) {
            val log = GL.glGetShaderInfoLog(s)
            GL.glDeleteShader(s)
            throw RuntimeException("Shader compile failed: $log")
        }
        return s
    }

    private fun linkProgram(vertSrc: String, fragSrc: String): Int {
        val vs = compileShader(GL.GL_VERTEX_SHADER, vertSrc)
        val fs = compileShader(GL.GL_FRAGMENT_SHADER, fragSrc)
        val p = GL.glCreateProgram()
        GL.glAttachShader(p, vs)
        GL.glAttachShader(p, fs)
        GL.glLinkProgram(p)
        val st = IntArray(1)
        GL.glGetProgramiv(p, GL.GL_LINK_STATUS, st, 0)
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        if (st[0] == 0) {
            val log = GL.glGetProgramInfoLog(p)
            GL.glDeleteProgram(p)
            throw RuntimeException("Program link failed: $log")
        }
        return p
    }

    private fun createStorageTexture(w: Int, h: Int, internalFormat: Int, filter: Int): Int {
        val id = IntArray(1)
        GL.glGenTextures(1, id, 0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, id[0])
        GL.glTexStorage2D(GL.GL_TEXTURE_2D, 1, internalFormat, w, h)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filter)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filter)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        return id[0]
    }

    /** Full-screen quad: attribute 0 = aPosition, attribute 1 = aTexCoord (v = 0 at bottom). */
    private class Quad {
        private val vao: Int
        private val vbo: Int

        init {
            val data = floatArrayOf(
                -1f, -1f, 0f, 0f,
                 1f, -1f, 1f, 0f,
                -1f,  1f, 0f, 1f,
                 1f,  1f, 1f, 1f
            )
            val fb = ByteBuffer.allocateDirect(data.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            fb.put(data)
            fb.position(0)
            val ids = IntArray(1)
            GL.glGenVertexArrays(1, ids, 0)
            vao = ids[0]
            GL.glBindVertexArray(vao)
            GL.glGenBuffers(1, ids, 0)
            vbo = ids[0]
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.size * 4, fb, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, false, 16, 0)
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, false, 16, 8)
            GL.glBindVertexArray(0)
        }

        fun draw() {
            GL.glBindVertexArray(vao)
            GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
            GL.glBindVertexArray(0)
        }

        fun release() {
            GL.glDeleteVertexArrays(1, intArrayOf(vao), 0)
            GL.glDeleteBuffers(1, intArrayOf(vbo), 0)
        }
    }

    // ---------------------------------------------------------------------------------------
    // Offscreen render targets (FBO + RGBA8 texture) used for preview readback
    // ---------------------------------------------------------------------------------------

    private class OffscreenTarget(val width: Int, val height: Int) {
        val fbo: Int
        private val texture: Int

        init {
            texture = createStorageTexture(width, height, GL.GL_RGBA8, GL.GL_LINEAR)
            val ids = IntArray(1)
            GL.glGenFramebuffers(1, ids, 0)
            fbo = ids[0]
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glFramebufferTexture2D(
                GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, texture, 0
            )
            val status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            check(status == GL.GL_FRAMEBUFFER_COMPLETE) {
                "Offscreen ${width}x$height framebuffer incomplete (status=0x${Integer.toHexString(status)})"
            }
        }

        fun bind() {
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glViewport(0, 0, width, height)
        }

        /** glReadPixels of the whole target into [dst] (bottom-up RGBA8). */
        fun readPixels(dst: ByteBuffer) {
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
            dst.clear()
            GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, dst)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        }

        fun release() {
            GL.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
            GL.glDeleteTextures(1, intArrayOf(texture), 0)
        }
    }

    /**
     * Cheap live-preview readback for the export: after the shader has drawn into the encoder surface
     * (and before eglSwapBuffers) the frame is blitted down to a small FBO and read with glReadPixels,
     * so the readback costs a few hundred KB instead of a full-resolution stall.
     */
    private class PreviewReader(private val srcW: Int, private val srcH: Int, maxDim: Int) {
        val outW: Int
        val outH: Int
        private val target: OffscreenTarget
        private val buffer: ByteBuffer

        init {
            val scale = min(1f, maxDim.toFloat() / max(srcW, srcH).toFloat())
            outW = max(2, (srcW * scale).roundToInt())
            outH = max(2, (srcH * scale).roundToInt())
            target = OffscreenTarget(outW, outH)
            buffer = ByteBuffer.allocateDirect(outW * outH * 4).order(ByteOrder.nativeOrder())
        }

        /** Must run on the GL thread with the encoder surface current, after drawing. Returns an upright bitmap. */
        fun capture(rotationDegrees: Int): Bitmap {
            drainGlErrors(null, "before preview capture") // clear stale errors so we only report our own
            try {
                GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
                GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, target.fbo)
                GL.glBlitFramebuffer(
                    0, 0, srcW, srcH, 0, 0, outW, outH,
                    GL.GL_COLOR_BUFFER_BIT, GL.GL_LINEAR
                )
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target.fbo)
                GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
                buffer.clear()
                GL.glReadPixels(0, 0, outW, outH, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, buffer)
            } finally {
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            }
            val err = GL.glGetError()
            check(err == GL.GL_NO_ERROR) { "GL error 0x${Integer.toHexString(err)} during preview blit/readback" }
            return rotateBitmap(bottomUpRgbaToBitmap(buffer, outW, outH), rotationDegrees)
        }

        fun release() {
            target.release()
        }
    }

    // ---------------------------------------------------------------------------------------
    // Blur renderer (frame N only + RGBA16F motion vectors)
    // ---------------------------------------------------------------------------------------

    /**
     * [w] x [h] is the frame; [fw] x [fh] the grid of the motion vectors (the engine may work on
     * smaller frames; the shader scales vectors by frameSize / flowSize), vectors in grid pixels.
     */
    private class BlurRenderer(
        context: Context,
        private val w: Int, private val h: Int,
        private val fw: Int, private val fh: Int,
        private val quad: Quad
    ) {
        private val program = linkProgram(
            readAsset(context, "fullscreen.vert"),
            readAsset(context, "rsmb_vector_blur.frag")
        )
        private val locFrame = GL.glGetUniformLocation(program, "uCurrentFrame")
        private val locVectors = GL.glGetUniformLocation(program, "uMotionVectors")
        private val locTileMax = GL.glGetUniformLocation(program, "uTileMax")
        private val locBlur = GL.glGetUniformLocation(program, "uBlurAmount")
        private val locSamples = GL.glGetUniformLocation(program, "uSamples")
        private val locTileSize = GL.glGetUniformLocation(program, "uTileSize")
        private val locDominant = GL.glGetUniformLocation(program, "uDominant")
        private val locSmooth = GL.glGetUniformLocation(program, "uSmoothLook")

        // Tile-max passes: the longest forward / backward vector of every TILE x TILE block, so a pixel
        // beside a fast object can tell that something fast may smear over it (see rsmb_tilemax.frag).
        private val tileProgram = linkProgram(
            readAsset(context, "fullscreen.vert"),
            readAsset(context, "rsmb_tilemax.frag")
        )
        private val locTileSrc = GL.glGetUniformLocation(tileProgram, "uSrc")
        private val locTileEdge = GL.glGetUniformLocation(tileProgram, "uTile")
        private val locTileAxis = GL.glGetUniformLocation(tileProgram, "uAxis")
        private val tile = (max(fw, fh) / 48).coerceIn(16, 64)
        private val tilesX = (fw + tile - 1) / tile
        private val tilesY = (fh + tile - 1) / tile

        private val frameTex = createStorageTexture(w, h, GL.GL_RGBA8, GL.GL_LINEAR)
        private val vectorTex = createStorageTexture(fw, fh, GL.GL_RGBA16F, GL.GL_NEAREST)
        private val tileTexX = createStorageTexture(tilesX, fh, GL.GL_RGBA16F, GL.GL_NEAREST)      // reduced along x
        private val tileTexXY = createStorageTexture(tilesX, tilesY, GL.GL_RGBA16F, GL.GL_NEAREST) // then along y
        private val tileFboX = createFloatFbo(tileTexX, "tile-x")
        private val tileFboXY = createFloatFbo(tileTexXY, "tile-xy")
        private val vectorBuf: FloatBuffer =
            ByteBuffer.allocateDirect(fw * fh * 4 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

        // Median of a sparse sample of the vector field = the motion of the picture as a whole
        // (camera motion). The shader treats whatever moves differently from it as being in front.
        private val domStep = max(1, Math.sqrt(fw.toDouble() * fh / 4096.0).toInt())
        private val domScratch = FloatArray(((fw + domStep - 1) / domStep) * ((fh + domStep - 1) / domStep))
        private val dominant = FloatArray(4)

        private fun createFloatFbo(texture: Int, what: String): Int {
            val ids = IntArray(1)
            GL.glGenFramebuffers(1, ids, 0)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, ids[0])
            GL.glFramebufferTexture2D(
                GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, texture, 0
            )
            val status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            check(status == GL.GL_FRAMEBUFFER_COMPLETE) {
                "RGBA16F $what framebuffer incomplete (status=0x${Integer.toHexString(status)})"
            }
            return ids[0]
        }

        private fun updateDominantMotion(vectors: FloatArray) {
            for (c in 0 until 4) {
                var n = 0
                var y = 0
                while (y < fh) {
                    var x = 0
                    while (x < fw) {
                        domScratch[n++] = vectors[(y * fw + x) * 4 + c]
                        x += domStep
                    }
                    y += domStep
                }
                java.util.Arrays.sort(domScratch, 0, n)
                dominant[c] = domScratch[n / 2]
            }
        }

        /**
         * Draws the blurred [rgba] frame. With [target] == null it renders into the currently bound EGL
         * surface (framebuffer 0, used by the encoder); otherwise into the given offscreen FBO.
         */
        fun draw(
            rgba: ByteBuffer,
            vectors: FloatArray,
            blurAmount: Float,
            samples: Int,
            target: OffscreenTarget? = null
        ) {
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)

            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, frameTex)
            rgba.position(0)
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)

            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, vectorTex)
            vectorBuf.clear()
            vectorBuf.put(vectors, 0, fw * fh * 4)
            vectorBuf.position(0)
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, fw, fh, GL.GL_RGBA, GL.GL_FLOAT, vectorBuf)

            // Smooth look reads neither the tile maxima nor the dominant motion (see the shader),
            // so those passes are skipped there.
            if (!smoothLook) {
                updateDominantMotion(vectors)

                // Tile-max reduction: vectors -> (tilesX x fh) -> (tilesX x tilesY).
                // Unit 2 (the final tile texture) is unbound meanwhile so no pass reads what it writes.
                GL.glActiveTexture(GL.GL_TEXTURE2)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                GL.glUseProgram(tileProgram)
                GL.glUniform1i(locTileEdge, tile)

                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, tileFboX)
                GL.glViewport(0, 0, tilesX, fh)
                GL.glUniform1i(locTileSrc, 1)
                GL.glUniform2i(locTileAxis, 1, 0)
                quad.draw()

                GL.glActiveTexture(GL.GL_TEXTURE3)
                GL.glBindTexture(GL.GL_TEXTURE_2D, tileTexX)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, tileFboXY)
                GL.glViewport(0, 0, tilesX, tilesY)
                GL.glUniform1i(locTileSrc, 3)
                GL.glUniform2i(locTileAxis, 0, 1)
                quad.draw()
            }

            GL.glActiveTexture(GL.GL_TEXTURE2)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tileTexXY)

            if (target != null) {
                target.bind()
            } else {
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                GL.glViewport(0, 0, w, h)
            }

            GL.glUseProgram(program)
            GL.glUniform1i(locFrame, 0)
            GL.glUniform1i(locVectors, 1)
            GL.glUniform1i(locTileMax, 2)
            GL.glUniform1f(locBlur, blurAmount)
            GL.glUniform1i(locSamples, samples)
            GL.glUniform1i(locTileSize, tile)
            GL.glUniform1i(locSmooth, if (smoothLook) 1 else 0)
            GL.glUniform4f(locDominant, dominant[0], dominant[1], dominant[2], dominant[3])
            quad.draw()
        }

        fun release() {
            GL.glDeleteTextures(4, intArrayOf(frameTex, vectorTex, tileTexX, tileTexXY), 0)
            GL.glDeleteFramebuffers(2, intArrayOf(tileFboX, tileFboXY), 0)
            GL.glDeleteProgram(program)
            GL.glDeleteProgram(tileProgram)
        }
    }

    // ---------------------------------------------------------------------------------------
    // Decoder: MediaExtractor + MediaCodec -> SurfaceTexture -> FBO -> RGBA + grayscale
    // ---------------------------------------------------------------------------------------

    private class FrameDecoder(
        context: Context,
        uri: Uri,
        info: VideoInfo,
        private val quad: Quad,
        startUs: Long,
        private val log: DiagLog
    ) {
        private val width = info.width
        private val height = info.height
        private val extractor = MediaExtractor()
        private lateinit var codec: MediaCodec
        private val frameThread = HandlerThread("rsmb-frame-callbacks")
        private lateinit var surfaceTexture: SurfaceTexture
        private lateinit var outputSurface: Surface
        private var oesTexture = 0
        private var oesProgram = 0
        private var locOes = 0
        private var locMatrix = 0
        private var fbo = 0
        private var fboTexture = 0
        private val frameSemaphore = Semaphore(0)
        private val stMatrix = FloatArray(16)
        private val bufferInfo = MediaCodec.BufferInfo()
        private var inputDone = false
        private var outputDone = false

        init {
            try {
                setup(context, uri, info, startUs)
            } catch (t: Throwable) {
                log.w("Decoder setup failed (mime=${info.mime}, ${info.width}x${info.height}); releasing partial resources")
                release()
                throw t
            }
        }

        private fun setup(context: Context, uri: Uri, info: VideoInfo, startUs: Long) {
            extractor.setDataSource(context, uri, null)
            extractor.selectTrack(info.trackIndex)
            val format = extractor.getTrackFormat(info.trackIndex)
            // Keep frames in coded orientation; rotation is restored via the muxer orientation hint.
            format.setInteger("rotation-degrees", 0)
            if (startUs > 0L) extractor.seekTo(startUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

            // External OES texture that receives decoder output.
            val ids = IntArray(1)
            GL.glGenTextures(1, ids, 0)
            oesTexture = ids[0]
            GL.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
            GL.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

            oesProgram = linkProgram(readAsset(context, "fullscreen.vert"), OES_FRAG)
            locOes = GL.glGetUniformLocation(oesProgram, "uOes")
            locMatrix = GL.glGetUniformLocation(oesProgram, "uSTMatrix")

            fboTexture = createStorageTexture(width, height, GL.GL_RGBA8, GL.GL_LINEAR)
            GL.glGenFramebuffers(1, ids, 0)
            fbo = ids[0]
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glFramebufferTexture2D(
                GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, fboTexture, 0
            )
            check(GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE) {
                "Decode framebuffer incomplete"
            }
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

            frameThread.start()
            surfaceTexture = SurfaceTexture(oesTexture)
            surfaceTexture.setDefaultBufferSize(width, height)
            surfaceTexture.setOnFrameAvailableListener(
                SurfaceTexture.OnFrameAvailableListener { frameSemaphore.release() },
                Handler(frameThread.looper)
            )
            outputSurface = Surface(surfaceTexture)

            codec = MediaCodec.createDecoderByType(info.mime)
            log.d("Decoder created: ${runCatching { codec.name }.getOrDefault("?")} for ${info.mime}")
            codec.configure(format, outputSurface, null, 0)
            codec.start()
            val outFormat = runCatching { codec.outputFormat.toString() }.getOrDefault("not available yet")
            log.d("Decoder started (surface output). Output format: $outFormat")
        }

        /** Decodes the next frame (presentation order) into [dst]. Returns false at end of stream. */
        fun readNext(dst: VideoFrame): Boolean {
            var lastActivity = SystemClock.elapsedRealtime()
            while (!outputDone) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(0)
                    if (inIdx >= 0) {
                        val buf = codec.getInputBuffer(inIdx)
                            ?: throw IllegalStateException("Decoder input buffer $inIdx is null")
                        val size = extractor.readSampleData(buf, 0)
                        if (size < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                        lastActivity = SystemClock.elapsedRealtime()
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000L)
                if (outIdx >= 0) {
                    lastActivity = SystemClock.elapsedRealtime()
                    val eos = bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    val render = bufferInfo.size > 0
                    val pts = bufferInfo.presentationTimeUs
                    codec.releaseOutputBuffer(outIdx, render)
                    if (eos) outputDone = true
                    if (render) {
                        captureFrame(dst, pts)
                        return true
                    }
                } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    lastActivity = SystemClock.elapsedRealtime()
                    log.d("Decoder output format changed: ${codec.outputFormat}")
                } else if (SystemClock.elapsedRealtime() - lastActivity > DECODER_STALL_TIMEOUT_MS) {
                    throw IllegalStateException(
                        "Decoder stalled: no input accepted or output produced for ${DECODER_STALL_TIMEOUT_MS} ms " +
                            "(inputDone=$inputDone, codec=${runCatching { codec.name }.getOrDefault("?")})"
                    )
                }
            }
            return false
        }

        private fun captureFrame(dst: VideoFrame, ptsUs: Long) {
            if (!frameSemaphore.tryAcquire(5, TimeUnit.SECONDS)) {
                throw IllegalStateException("Timed out waiting for a decoded frame")
            }
            surfaceTexture.updateTexImage()
            surfaceTexture.getTransformMatrix(stMatrix)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glViewport(0, 0, width, height)
            GL.glUseProgram(oesProgram)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
            GL.glUniform1i(locOes, 0)
            GL.glUniformMatrix4fv(locMatrix, 1, false, stMatrix, 0)
            quad.draw()

            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
            dst.rgba.clear()
            GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, dst.rgba)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

            // Rec.601 luma, same bottom-up row order as the RGBA buffer (native: no copy, no per-pixel JVM work).
            dst.rgba.position(0)
            NativeFlow.rgbaToGray(dst.rgba, dst.gray, width * height)
            dst.ptsUs = ptsUs
        }

        /** Safe to call at any point, including after a partially failed construction. */
        fun release() {
            if (::codec.isInitialized) {
                runCatching { codec.stop() }
                runCatching { codec.release() }
            }
            if (::outputSurface.isInitialized) runCatching { outputSurface.release() }
            if (::surfaceTexture.isInitialized) runCatching { surfaceTexture.release() }
            runCatching { frameThread.quitSafely() }
            runCatching { extractor.release() }
            runCatching {
                GL.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
                GL.glDeleteTextures(2, intArrayOf(fboTexture, oesTexture), 0)
                GL.glDeleteProgram(oesProgram)
            }
        }
    }

    // ---------------------------------------------------------------------------------------
    // Encoder: MediaCodec (AVC, Surface input) + MediaMuxer
    // ---------------------------------------------------------------------------------------

    private class Mp4Encoder(
        outFile: File,
        width: Int,
        height: Int,
        fps: Float,
        bitrate: Int,
        rotation: Int,
        private val audioFormat: MediaFormat?,
        private val log: DiagLog
    ) {
        private val codec: MediaCodec
        private val muxer: MediaMuxer
        val inputSurface: Surface
        private val bufferInfo = MediaCodec.BufferInfo()
        private var videoTrack = -1
        private var audioTrack = -1
        private var muxerStarted = false
        private var videoSamples = 0

        init {
            val c = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            val m = try {
                MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            } catch (t: Throwable) {
                runCatching { c.release() }
                throw t
            }
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height)
            val surface: Surface = try {
                m.setOrientationHint(if (rotation % 90 == 0) ((rotation % 360) + 360) % 360 else 0)
                format.setInteger(
                    MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
                )
                format.setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
                format.setInteger(MediaFormat.KEY_FRAME_RATE, fps.roundToInt().coerceIn(1, 240))
                format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
                c.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                val s = c.createInputSurface()
                c.start()
                s
            } catch (t: Throwable) {
                log.w(
                    "Encoder setup failed (encoder=${runCatching { c.name }.getOrDefault("?")}, format=$format); " +
                        "releasing encoder and muxer"
                )
                runCatching { c.release() }
                runCatching { m.release() }
                throw t
            }
            codec = c
            muxer = m
            inputSurface = surface
            log.d(
                "Encoder started: ${runCatching { c.name }.getOrDefault("?")} (${MediaFormat.MIMETYPE_VIDEO_AVC}) " +
                    "${width}x$height @ ${fps.roundToInt().coerceIn(1, 240)} fps, $bitrate bps, " +
                    "colorFormat=0x${Integer.toHexString(MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)} (Surface), " +
                    "I-frame interval=1 s, orientation hint=${if (rotation % 90 == 0) ((rotation % 360) + 360) % 360 else 0} deg"
            )
        }

        fun drain(endOfStream: Boolean) {
            if (endOfStream) codec.signalEndOfInputStream()
            var idle = 0
            while (true) {
                val idx = codec.dequeueOutputBuffer(bufferInfo, if (endOfStream) 10_000L else 0L)
                when {
                    idx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (!endOfStream) return
                        if (++idle > 1000) throw IllegalStateException("Encoder never signalled end of stream")
                    }
                    idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> startMuxer(codec.outputFormat)
                    idx >= 0 -> {
                        idle = 0
                        val buf = codec.getOutputBuffer(idx)
                            ?: throw IllegalStateException("Encoder output buffer $idx is null")
                        if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) bufferInfo.size = 0
                        if (bufferInfo.size > 0 && muxerStarted) {
                            buf.position(bufferInfo.offset)
                            buf.limit(bufferInfo.offset + bufferInfo.size)
                            muxer.writeSampleData(videoTrack, buf, bufferInfo)
                            videoSamples++
                        }
                        codec.releaseOutputBuffer(idx, false)
                        if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                            if (endOfStream) log.d("Encoder reached end of stream ($videoSamples video samples muxed)")
                            return
                        }
                    }
                }
            }
        }

        private fun startMuxer(videoFormat: MediaFormat) {
            check(!muxerStarted) { "Encoder output format changed twice" }
            log.d("Encoder output format: $videoFormat")
            videoTrack = muxer.addTrack(videoFormat)
            val af = audioFormat
            if (af != null) {
                audioTrack = try {
                    muxer.addTrack(af)
                } catch (e: Exception) {
                    log.w("Muxer rejected the audio track; output will have no audio.\n${Log.getStackTraceString(e)}")
                    -1
                }
            }
            muxer.start()
            muxerStarted = true
            log.d("Muxer started (video track=$videoTrack, audio track=$audioTrack)")
        }

        /** Copies the original compressed audio samples untouched (original timestamps). */
        fun copyAudio(extractor: MediaExtractor) {
            val af = audioFormat ?: return
            if (audioTrack < 0 || !muxerStarted) return
            val maxSize = if (af.containsKey(MediaFormat.KEY_MAX_INPUT_SIZE)) {
                af.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE)
            } else 1 shl 20
            val buf = ByteBuffer.allocateDirect(maxSize.coerceAtLeast(64 * 1024))
            val info = MediaCodec.BufferInfo()
            var count = 0
            extractor.seekTo(0L, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
            while (true) {
                buf.clear()
                val size = extractor.readSampleData(buf, 0)
                if (size < 0) break
                val flags = if (extractor.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) {
                    MediaCodec.BUFFER_FLAG_KEY_FRAME
                } else 0
                info.set(0, size, extractor.sampleTime, flags)
                muxer.writeSampleData(audioTrack, buf, info)
                count++
                extractor.advance()
            }
            log.d("Audio copied: $count samples")
        }

        fun release() {
            runCatching { codec.stop() }
            runCatching { codec.release() }
            runCatching { inputSurface.release() }
            if (muxerStarted) runCatching { muxer.stop() }
            runCatching { muxer.release() }
        }
    }

    // ---------------------------------------------------------------------------------------
    // EGL (OpenGL ES 3.2 with 3.x fallback)
    // ---------------------------------------------------------------------------------------

    private class EglCore(recordable: Boolean, surfaceType: Int, log: DiagLog) {
        private val display: EGLDisplay = initDisplay(log)
        private val config: EGLConfig
        private val context: EGLContext

        init {
            val built = try {
                createConfigAndContext(recordable, surfaceType, log)
            } catch (t: Throwable) {
                runCatching { EGL14.eglTerminate(display) }
                throw t
            }
            config = built.first
            context = built.second
        }

        private fun initDisplay(log: DiagLog): EGLDisplay {
            val d = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            check(d != EGL14.EGL_NO_DISPLAY) { "No EGL display" }
            val version = IntArray(2)
            check(EGL14.eglInitialize(d, version, 0, version, 1)) {
                "eglInitialize failed (EGL error 0x${Integer.toHexString(EGL14.eglGetError())})"
            }
            log.d("EGL ${version[0]}.${version[1]} initialised")
            return d
        }

        private fun createConfigAndContext(
            recordable: Boolean,
            surfaceType: Int,
            log: DiagLog
        ): Pair<EGLConfig, EGLContext> {
            val attribs = mutableListOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, 0x0040, // EGL_OPENGL_ES3_BIT_KHR
                EGL14.EGL_SURFACE_TYPE, surfaceType
            )
            if (recordable) {
                attribs.add(0x3142) // EGL_RECORDABLE_ANDROID
                attribs.add(1)
            }
            attribs.add(EGL14.EGL_NONE)

            val configs = arrayOfNulls<EGLConfig>(1)
            val num = IntArray(1)
            check(
                EGL14.eglChooseConfig(display, attribs.toIntArray(), 0, configs, 0, 1, num, 0) && num[0] > 0
            ) { "No suitable EGL config (recordable=$recordable, surfaceType=0x${Integer.toHexString(surfaceType)})" }
            val chosen = configs[0]!!

            var ctx = EGL14.eglCreateContext(
                display, chosen, EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, 0x30FB /* MINOR_VERSION */, 2, EGL14.EGL_NONE), 0
            )
            if (ctx == null || ctx == EGL14.EGL_NO_CONTEXT) {
                log.w(
                    "OpenGL ES 3.2 context unavailable (EGL error 0x${Integer.toHexString(EGL14.eglGetError())}); " +
                        "falling back to ES 3.0"
                )
                ctx = EGL14.eglCreateContext(
                    display, chosen, EGL14.EGL_NO_CONTEXT,
                    intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0
                )
                if (ctx != null && ctx != EGL14.EGL_NO_CONTEXT) log.d("OpenGL ES 3.0 context created (3.2 not available)")
            } else {
                log.d("OpenGL ES 3.2 context created")
            }
            val created = ctx
            check(created != null && created != EGL14.EGL_NO_CONTEXT) {
                "Could not create an OpenGL ES 3.x context (EGL error 0x${Integer.toHexString(EGL14.eglGetError())})"
            }
            return Pair(chosen, created)
        }

        fun createWindowSurface(surface: Surface): EGLSurface {
            val s = EGL14.eglCreateWindowSurface(display, config, surface, intArrayOf(EGL14.EGL_NONE), 0)
            check(s != null && s != EGL14.EGL_NO_SURFACE) {
                "eglCreateWindowSurface failed (EGL error 0x${Integer.toHexString(EGL14.eglGetError())})"
            }
            return s
        }

        fun createPbufferSurface(w: Int, h: Int): EGLSurface {
            val s = EGL14.eglCreatePbufferSurface(
                display, config,
                intArrayOf(EGL14.EGL_WIDTH, w, EGL14.EGL_HEIGHT, h, EGL14.EGL_NONE), 0
            )
            check(s != null && s != EGL14.EGL_NO_SURFACE) {
                "eglCreatePbufferSurface failed (EGL error 0x${Integer.toHexString(EGL14.eglGetError())})"
            }
            return s
        }

        fun makeCurrent(surface: EGLSurface) {
            check(EGL14.eglMakeCurrent(display, surface, surface, context)) {
                "eglMakeCurrent failed (EGL error 0x${Integer.toHexString(EGL14.eglGetError())})"
            }
        }

        fun setPresentationTime(surface: EGLSurface, nanos: Long) {
            EGLExt.eglPresentationTimeANDROID(display, surface, nanos)
        }

        fun swapBuffers(surface: EGLSurface) {
            check(EGL14.eglSwapBuffers(display, surface)) {
                "eglSwapBuffers failed (EGL error 0x${Integer.toHexString(EGL14.eglGetError())})"
            }
        }

        fun destroySurface(surface: EGLSurface) {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            EGL14.eglDestroySurface(display, surface)
        }

        fun release() {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            EGL14.eglDestroyContext(display, context)
            EGL14.eglReleaseThread()
            EGL14.eglTerminate(display)
        }
    }

    // ---------------------------------------------------------------------------------------
    // Diagnostics
    // ---------------------------------------------------------------------------------------

    /**
     * Timestamped diagnostic sink: every line goes to the caller's `onLog` as "[HH:mm:ss.SSS] message"
     * and to logcat (tag "OpenVectorBlur"). A throwing `onLog` can never break the pipeline.
     */
    private class DiagLog(private val sink: (String) -> Unit) {
        private val format = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)
        private var sinkBroken = false

        fun d(message: String) {
            Log.d(TAG, message)
            emit(message)
        }

        fun w(message: String) {
            Log.w(TAG, message)
            emit("WARN: $message")
        }

        /** Logs [message] followed by the full `Log.getStackTraceString(t)`. */
        fun e(message: String, t: Throwable) {
            val trace = Log.getStackTraceString(t)
            Log.e(TAG, message, t)
            emit("ERROR: $message\n$trace")
        }

        @Synchronized
        private fun emit(line: String) {
            if (sinkBroken) return
            try {
                sink("[${format.format(Date())}] $line")
            } catch (t: Throwable) {
                sinkBroken = true
                Log.w(TAG, "onLog callback threw; further diagnostics go to logcat only", t)
            }
        }
    }
}
