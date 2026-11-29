package com.openvectorblur

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.media.MediaCodec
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
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Semaphore
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

/**
 * Offline RSMB-style vector motion blur for video.
 *
 * Pipeline per frame N: decode (MediaCodec -> SurfaceTexture -> RGBA) -> grayscale ->
 * NativeFlow bidirectional vectors -> GLES 3.2 blur of frame N only -> MediaCodec AVC + MediaMuxer.
 *
 * - Frame count, per-frame timestamps, width/height and rotation are preserved (no interpolation).
 * - All frames and vectors are kept in GL "bottom-up" row order so pixel rows, vector Y and UV agree.
 * - Motion vectors returned by NativeFlow are expected in UV units (as consumed by rsmb_vector_blur.frag).
 */
object VideoBlurProcessor {

    @Volatile private var engineReady = false
    private val previewMutex = Mutex()

    private fun ensureEngine() {
        if (!engineReady) {
            synchronized(this) {
                if (!engineReady) {
                    NativeFlow.initEngine()
                    engineReady = true
                }
            }
        }
    }

    /**
     * Renders the whole video with motion blur into [outputFile] (H.264/MP4, original audio copied).
     * [onProgress] receives 0..1 and is invoked on the worker thread, so post to the UI thread yourself.
     */
    suspend fun processVideo(
        context: Context,
        inputUri: Uri,
        outputFile: File,
        blurAmount: Float,
        sensitivity: Float,
        samples: Int,
        onProgress: (Float) -> Unit
    ): File = withContext(Dispatchers.IO) {
        ensureEngine()
        runProcess(
            context.applicationContext, inputUri, outputFile,
            blurAmount, sensitivity, samples, onProgress
        ) { ensureActive() }
        outputFile
    }

    /**
     * Renders the blurred frame displayed at [positionMs]. The bitmap is rotated upright
     * for display, using the video's rotation metadata.
     */
    suspend fun renderSinglePreviewFrame(
        context: Context,
        videoUri: Uri,
        positionMs: Long,
        blurAmount: Float,
        sensitivity: Float,
        samples: Int
    ): Bitmap = previewMutex.withLock {
        withContext(Dispatchers.IO) {
            ensureEngine()
            renderPreview(
                context.applicationContext, videoUri, positionMs,
                blurAmount, sensitivity, samples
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
        onProgress: (Float) -> Unit,
        checkActive: () -> Unit
    ) {
        val info = probe(context, uri)
        val w = info.width
        val h = info.height

        outFile.absoluteFile.parentFile?.mkdirs()
        if (outFile.exists()) outFile.delete()

        var audioExtractor: MediaExtractor? = null
        var audioFormat: MediaFormat? = null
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
                        break
                    }
                }
            } catch (e: Exception) {
                // No usable audio; continue with video only.
            }
            if (audioExtractor == null) runCatching { ex.release() }
        }

        var encoder: Mp4Encoder? = null
        var egl: EglCore? = null
        var encSurface: EGLSurface? = null
        var quad: Quad? = null
        var decoder: FrameDecoder? = null
        var renderer: BlurRenderer? = null
        var success = false

        try {
            val enc = Mp4Encoder(outFile, w, h, info.fps, info.bitrate, info.rotation, audioFormat)
            encoder = enc
            val core = EglCore(recordable = true, surfaceType = EGL14.EGL_WINDOW_BIT)
            egl = core
            val surf = core.createWindowSurface(enc.inputSurface)
            encSurface = surf
            core.makeCurrent(surf)

            val q = Quad(); quad = q
            val dec = FrameDecoder(context, uri, info, q, -1L); decoder = dec
            val rend = BlurRenderer(context, w, h, q); renderer = rend
            val vectors = FloatArray(w * h * 4)

            var prev: VideoFrame? = null
            var curr = VideoFrame(w, h)
            if (!dec.readNext(curr)) throw IllegalStateException("Video contains no decodable frames")
            var next = VideoFrame(w, h)
            var hasNext = dec.readNext(next)

            while (true) {
                checkActive()
                val p = prev ?: curr
                val n = if (hasNext) next else curr

                NativeFlow.computeBidirectionalVectors(p.gray, curr.gray, n.gray, w, h, sensitivity, vectors)
                rend.draw(curr.rgba, vectors, blurAmount, samples)

                core.setPresentationTime(surf, curr.ptsUs * 1000L)
                core.swapBuffers(surf)
                enc.drain(false)

                if (info.durationUs > 0) {
                    onProgress((curr.ptsUs.toFloat() / info.durationUs.toFloat()).coerceIn(0f, 0.99f))
                }

                if (!hasNext) break
                val recycled = prev ?: VideoFrame(w, h)
                prev = curr
                curr = next
                next = recycled
                hasNext = dec.readNext(next)
            }

            enc.drain(true)
            audioExtractor?.let { enc.copyAudio(it) }
            onProgress(1f)
            success = true
        } finally {
            runCatching { renderer?.release() }
            runCatching { decoder?.release() }
            runCatching { quad?.release() }
            val e = egl
            if (e != null) {
                encSurface?.let { runCatching { e.destroySurface(it) } }
                runCatching { e.release() }
            }
            runCatching { encoder?.release() }
            runCatching { audioExtractor?.release() }
            if (!success) runCatching { outFile.delete() }
        }
    }

    // ---------------------------------------------------------------------------------------
    // Single frame preview
    // ---------------------------------------------------------------------------------------

    private fun renderPreview(
        context: Context,
        uri: Uri,
        positionMs: Long,
        blurAmount: Float,
        sensitivity: Float,
        samples: Int,
        checkActive: () -> Unit
    ): Bitmap {
        val info = probe(context, uri)
        val w = info.width
        val h = info.height
        val targetUs = positionMs.coerceAtLeast(0L) * 1000L
        val frameUs = (1_000_000f / info.fps).toLong()
        // Seek one frame early so a keyframe at the target still has a previous neighbour.
        val seekUs = (targetUs - frameUs).coerceAtLeast(0L)

        var egl: EglCore? = null
        var pbuffer: EGLSurface? = null
        var quad: Quad? = null
        var decoder: FrameDecoder? = null
        var renderer: BlurRenderer? = null

        try {
            val core = EglCore(recordable = false, surfaceType = EGL14.EGL_PBUFFER_BIT)
            egl = core
            val surf = core.createPbufferSurface(w, h)
            pbuffer = surf
            core.makeCurrent(surf)

            val q = Quad(); quad = q
            val dec = FrameDecoder(context, uri, info, q, seekUs); decoder = dec
            val rend = BlurRenderer(context, w, h, q); renderer = rend

            var prev: VideoFrame? = null
            var curr = VideoFrame(w, h)
            if (!dec.readNext(curr)) throw IllegalStateException("Could not decode a frame at $positionMs ms")
            var next = VideoFrame(w, h)
            var hasNext = dec.readNext(next)

            // Advance until curr is the last frame with pts <= target.
            while (hasNext && next.ptsUs <= targetUs) {
                checkActive()
                val recycled = prev ?: VideoFrame(w, h)
                prev = curr
                curr = next
                next = recycled
                hasNext = dec.readNext(next)
            }

            val p = prev ?: curr
            val n = if (hasNext) next else curr
            val vectors = FloatArray(w * h * 4)
            NativeFlow.computeBidirectionalVectors(p.gray, curr.gray, n.gray, w, h, sensitivity, vectors)
            rend.draw(curr.rgba, vectors, blurAmount, samples)

            // Read back (bottom-up) and flip into a top-down bitmap.
            val readBuf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glReadPixels(0, 0, w, h, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, readBuf)
            val raw = ByteArray(w * h * 4)
            readBuf.position(0)
            readBuf.get(raw)
            val flipped = ByteArray(raw.size)
            val rowBytes = w * 4
            for (y in 0 until h) {
                System.arraycopy(raw, (h - 1 - y) * rowBytes, flipped, y * rowBytes, rowBytes)
            }
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bmp.copyPixelsFromBuffer(ByteBuffer.wrap(flipped))

            return if (info.rotation != 0) {
                val m = Matrix().apply { postRotate(info.rotation.toFloat()) }
                val rotated = Bitmap.createBitmap(bmp, 0, 0, w, h, m, true)
                if (rotated !== bmp) bmp.recycle()
                rotated
            } else bmp
        } finally {
            runCatching { renderer?.release() }
            runCatching { decoder?.release() }
            runCatching { quad?.release() }
            val e = egl
            if (e != null) {
                pbuffer?.let { runCatching { e.destroySurface(it) } }
                runCatching { e.release() }
            }
        }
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
        val durationUs: Long
    )

    private fun probe(context: Context, uri: Uri): VideoInfo {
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
            val fps = (estimateFps(ex) ?: format.frameRateOrNull() ?: 30f).let { if (it > 0f) it else 30f }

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

            return VideoInfo(track, mime, width, height, ((rot % 360) + 360) % 360, fps, bitrate, duration)
        } finally {
            runCatching { ex.release() }
        }
    }

    private fun MediaFormat.frameRateOrNull(): Float? {
        if (!containsKey(MediaFormat.KEY_FRAME_RATE)) return null
        return try {
            getInteger(MediaFormat.KEY_FRAME_RATE).toFloat()
        } catch (e: Exception) {
            try { getFloat(MediaFormat.KEY_FRAME_RATE) } catch (e2: Exception) { null }
        }
    }

    /** Average frame rate from the first sample timestamps (track must already be selected). */
    private fun estimateFps(ex: MediaExtractor): Float? {
        val times = ArrayList<Long>()
        while (times.size < 120) {
            val t = ex.sampleTime
            if (t < 0) break
            times.add(t)
            if (!ex.advance()) break
        }
        if (times.size < 2) return null
        times.sort()
        val span = times.last() - times.first()
        if (span <= 0L) return null
        return (times.size - 1) * 1_000_000f / span
    }

    // ---------------------------------------------------------------------------------------
    // Frame container
    // ---------------------------------------------------------------------------------------

    private class VideoFrame(width: Int, height: Int) {
        val rgba: ByteBuffer = ByteBuffer.allocateDirect(width * height * 4).order(ByteOrder.nativeOrder())
        val gray = ByteArray(width * height)
        var ptsUs = 0L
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
    // Blur renderer (frame N only + RGBA16F motion vectors)
    // ---------------------------------------------------------------------------------------

    private class BlurRenderer(context: Context, private val w: Int, private val h: Int, private val quad: Quad) {
        private val program = linkProgram(
            readAsset(context, "fullscreen.vert"),
            readAsset(context, "rsmb_vector_blur.frag")
        )
        private val locFrame = GL.glGetUniformLocation(program, "uCurrentFrame")
        private val locVectors = GL.glGetUniformLocation(program, "uMotionVectors")
        private val locBlur = GL.glGetUniformLocation(program, "uBlurAmount")
        private val locSamples = GL.glGetUniformLocation(program, "uSamples")
        private val frameTex = createStorageTexture(w, h, GL.GL_RGBA8, GL.GL_LINEAR)
        private val vectorTex = createStorageTexture(w, h, GL.GL_RGBA16F, GL.GL_NEAREST)
        private val vectorBuf: FloatBuffer =
            ByteBuffer.allocateDirect(w * h * 4 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

        /** Draws the blurred [rgba] frame into the currently bound EGL surface (framebuffer 0). */
        fun draw(rgba: ByteBuffer, vectors: FloatArray, blurAmount: Float, samples: Int) {
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glViewport(0, 0, w, h)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)

            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, frameTex)
            rgba.position(0)
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)

            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, vectorTex)
            vectorBuf.clear()
            vectorBuf.put(vectors, 0, w * h * 4)
            vectorBuf.position(0)
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGBA, GL.GL_FLOAT, vectorBuf)

            GL.glUseProgram(program)
            GL.glUniform1i(locFrame, 0)
            GL.glUniform1i(locVectors, 1)
            GL.glUniform1f(locBlur, blurAmount)
            GL.glUniform1i(locSamples, samples)
            quad.draw()
        }

        fun release() {
            GL.glDeleteTextures(2, intArrayOf(frameTex, vectorTex), 0)
            GL.glDeleteProgram(program)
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
        startUs: Long
    ) {
        private val width = info.width
        private val height = info.height
        private val extractor = MediaExtractor()
        private val codec: MediaCodec
        private val frameThread = HandlerThread("rsmb-frame-callbacks")
        private val surfaceTexture: SurfaceTexture
        private val outputSurface: Surface
        private val oesTexture: Int
        private val oesProgram: Int
        private val locOes: Int
        private val locMatrix: Int
        private val fbo: Int
        private val fboTexture: Int
        private val frameSemaphore = Semaphore(0)
        private val stMatrix = FloatArray(16)
        private val bufferInfo = MediaCodec.BufferInfo()
        private val scratch = ByteArray(width * height * 4)
        private var inputDone = false
        private var outputDone = false

        init {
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
            codec.configure(format, outputSurface, null, 0)
            codec.start()
        }

        /** Decodes the next frame (presentation order) into [dst]. Returns false at end of stream. */
        fun readNext(dst: VideoFrame): Boolean {
            while (!outputDone) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(0)
                    if (inIdx >= 0) {
                        val buf = codec.getInputBuffer(inIdx)!!
                        val size = extractor.readSampleData(buf, 0)
                        if (size < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000L)
                if (outIdx >= 0) {
                    val eos = bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    val render = bufferInfo.size > 0
                    val pts = bufferInfo.presentationTimeUs
                    codec.releaseOutputBuffer(outIdx, render)
                    if (eos) outputDone = true
                    if (render) {
                        captureFrame(dst, pts)
                        return true
                    }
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

            // Rec.601 luma, same bottom-up row order as the RGBA buffer.
            dst.rgba.position(0)
            dst.rgba.get(scratch)
            dst.rgba.position(0)
            val gray = dst.gray
            var s = 0
            for (i in gray.indices) {
                val r = scratch[s].toInt() and 0xFF
                val g = scratch[s + 1].toInt() and 0xFF
                val b = scratch[s + 2].toInt() and 0xFF
                gray[i] = ((77 * r + 150 * g + 29 * b) shr 8).toByte()
                s += 4
            }
            dst.ptsUs = ptsUs
        }

        fun release() {
            runCatching { codec.stop() }
            runCatching { codec.release() }
            runCatching { outputSurface.release() }
            runCatching { surfaceTexture.release() }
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
        private val audioFormat: MediaFormat?
    ) {
        private val codec: MediaCodec
        val inputSurface: Surface
        private val muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        private val bufferInfo = MediaCodec.BufferInfo()
        private var videoTrack = -1
        private var audioTrack = -1
        private var muxerStarted = false

        init {
            muxer.setOrientationHint(if (rotation % 90 == 0) ((rotation % 360) + 360) % 360 else 0)
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height)
            format.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                android.media.MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
            )
            format.setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            format.setInteger(MediaFormat.KEY_FRAME_RATE, fps.roundToInt().coerceIn(1, 240))
            format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            inputSurface = codec.createInputSurface()
            codec.start()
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
                        }
                        codec.releaseOutputBuffer(idx, false)
                        if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return
                    }
                }
            }
        }

        private fun startMuxer(videoFormat: MediaFormat) {
            check(!muxerStarted) { "Encoder output format changed twice" }
            videoTrack = muxer.addTrack(videoFormat)
            val af = audioFormat
            if (af != null) {
                audioTrack = try { muxer.addTrack(af) } catch (e: Exception) { -1 }
            }
            muxer.start()
            muxerStarted = true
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
                extractor.advance()
            }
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

    private class EglCore(recordable: Boolean, surfaceType: Int) {
        private val display: EGLDisplay
        private var context: EGLContext
        private val config: EGLConfig

        init {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            check(display != EGL14.EGL_NO_DISPLAY) { "No EGL display" }
            val version = IntArray(2)
            check(EGL14.eglInitialize(display, version, 0, version, 1)) { "eglInitialize failed" }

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
            ) { "No suitable EGL config" }
            config = configs[0]!!

            var ctx = EGL14.eglCreateContext(
                display, config, EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, 0x30FB /* MINOR_VERSION */, 2, EGL14.EGL_NONE), 0
            )
            if (ctx == null || ctx == EGL14.EGL_NO_CONTEXT) {
                ctx = EGL14.eglCreateContext(
                    display, config, EGL14.EGL_NO_CONTEXT,
                    intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0
                )
            }
            check(ctx != null && ctx != EGL14.EGL_NO_CONTEXT) { "Could not create an OpenGL ES 3.x context" }
            context = ctx
        }

        fun createWindowSurface(surface: Surface): EGLSurface {
            val s = EGL14.eglCreateWindowSurface(display, config, surface, intArrayOf(EGL14.EGL_NONE), 0)
            check(s != null && s != EGL14.EGL_NO_SURFACE) { "eglCreateWindowSurface failed" }
            return s
        }

        fun createPbufferSurface(w: Int, h: Int): EGLSurface {
            val s = EGL14.eglCreatePbufferSurface(
                display, config,
                intArrayOf(EGL14.EGL_WIDTH, w, EGL14.EGL_HEIGHT, h, EGL14.EGL_NONE), 0
            )
            check(s != null && s != EGL14.EGL_NO_SURFACE) { "eglCreatePbufferSurface failed" }
            return s
        }

        fun makeCurrent(surface: EGLSurface) {
            check(EGL14.eglMakeCurrent(display, surface, surface, context)) { "eglMakeCurrent failed" }
        }

        fun setPresentationTime(surface: EGLSurface, nanos: Long) {
            EGLExt.eglPresentationTimeANDROID(display, surface, nanos)
        }

        fun swapBuffers(surface: EGLSurface) {
            check(EGL14.eglSwapBuffers(display, surface)) { "eglSwapBuffers failed" }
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
}
