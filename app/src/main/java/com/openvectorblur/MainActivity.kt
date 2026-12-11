package com.openvectorblur

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.color.MaterialColors
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.slider.Slider
import com.google.android.material.snackbar.Snackbar
import com.google.android.material.appbar.MaterialToolbar
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {

    private lateinit var root: LinearLayout
    private lateinit var preview: ImageView
    private lateinit var previewHint: TextView
    private lateinit var timelineSlider: Slider
    private lateinit var timelineLabel: TextView
    private lateinit var blurSlider: Slider
    private lateinit var blurLabel: TextView
    private lateinit var sensitivitySlider: Slider
    private lateinit var sensitivityLabel: TextView
    private lateinit var samplesSlider: Slider
    private lateinit var samplesLabel: TextView
    private lateinit var overlaySwitch: SwitchCompat
    private lateinit var fineSwitch: SwitchCompat
    private lateinit var fastSwitch: SwitchCompat
    private lateinit var selectButton: MaterialButton
    private lateinit var exportButton: MaterialButton
    private lateinit var progress: LinearProgressIndicator
    private lateinit var progressText: TextView
    private lateinit var logView: TextView
    private val logBuffer = StringBuilder()

    private var videoUri: Uri? = null
    private var durationMs: Long = 0L
    private var previewJob: Job? = null
    private var exporting = false

    private val pickVideo = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) onVideoSelected(uri)
    }

    private val requestLegacyStorage =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startExport() else snack("Storage permission is required to save to the Gallery.")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        // No XML themes exist yet, so force a Material 3 dark theme programmatically.
        setTheme(com.google.android.material.R.style.Theme_Material3_Dark_NoActionBar)
        super.onCreate(savedInstanceState)
        buildUi()
        updateLabels()
        setControlsEnabled(false)
    }

    // ------------------------------------------------------------------------------------
    // UI construction
    // ------------------------------------------------------------------------------------

    private fun Int.dp(): Int = (this * resources.displayMetrics.density).roundToInt()

    private fun themeColor(attr: Int, fallback: Int): Int = MaterialColors.getColor(this, attr, fallback)

    private fun buildUi() {
        val surface = themeColor(com.google.android.material.R.attr.colorSurface, Color.parseColor("#121212"))
        val surfaceVariant = themeColor(
            com.google.android.material.R.attr.colorSurfaceVariant, Color.parseColor("#2A2A2A")
        )
        val onSurface = themeColor(com.google.android.material.R.attr.colorOnSurface, Color.WHITE)
        val onSurfaceVariant = themeColor(
            com.google.android.material.R.attr.colorOnSurfaceVariant, Color.LTGRAY
        )

        root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(surface)
            fitsSystemWindows = true
        }

        val toolbar = MaterialToolbar(this).apply {
            title = "OpenVectorBlur (Per-Pixel RSMB)"
            setTitleTextColor(onSurface)
            setBackgroundColor(surface)
        }
        
        // Credits button (top right)
        val creditsIcon = ContextCompat.getDrawable(this, android.R.drawable.ic_dialog_info)
        	?.mutate()
    		?.also { it.setTint(onSurface) }
        toolbar.menu.add(0, 1, 0, "Credits").apply {
        	icon = creditsIcon
    		setShowAsAction(android.view.MenuItem.SHOW_AS_ACTION_ALWAYS)
        }
        
        toolbar.setOnMenuItemClickListener { item ->
            if (item.itemId == 1) {
                startActivity(Intent(this, CreditsActivity::class.java))
            true
        	} else false
        }
        root.addView(toolbar, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ))

        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(16.dp(), 8.dp(), 16.dp(), 24.dp())
        }

        // Preview area
        val previewFrame = android.widget.FrameLayout(this).apply {
            setBackgroundColor(surfaceVariant)
        }
        preview = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            adjustViewBounds = true
            contentDescription = "RSMB motion blur preview"
        }
        previewHint = TextView(this).apply {
            text = "Select a video to preview the motion blur"
            setTextColor(onSurfaceVariant)
            gravity = Gravity.CENTER
        }
        previewFrame.addView(preview, android.widget.FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT
        ))
        previewFrame.addView(previewHint, android.widget.FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT
        ))
        content.addView(previewFrame, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 280.dp()
        ))

        // Timeline
        timelineLabel = label(onSurface)
        timelineSlider = Slider(this).apply {
            valueFrom = 0f
            valueTo = 1f
            value = 0f
            stepSize = 0f
        }
        content.addView(timelineLabel, labelParams(top = 12.dp()))
        content.addView(timelineSlider, sliderParams())

        // Parameters
        blurLabel = label(onSurface)
        blurSlider = Slider(this).apply {
            valueFrom = 0f; valueTo = 1.5f; value = 0.5f; stepSize = 0f
        }
        sensitivityLabel = label(onSurface)
        sensitivitySlider = Slider(this).apply {
            valueFrom = 0f; valueTo = 1f; value = 0.75f; stepSize = 0f
        }
        samplesLabel = label(onSurface)
        samplesSlider = Slider(this).apply {
            valueFrom = 8f; valueTo = 32f; value = 16f; stepSize = 1f
        }
        content.addView(blurLabel, labelParams(top = 8.dp()))
        content.addView(blurSlider, sliderParams())
        content.addView(sensitivityLabel, labelParams(top = 4.dp()))
        content.addView(sensitivitySlider, sliderParams())
        content.addView(samplesLabel, labelParams(top = 4.dp()))
        content.addView(samplesSlider, sliderParams())

        // Options (toggles with a short explanation under each)
        overlaySwitch = SwitchCompat(this).apply {
            text = "Overlay tracking"
            setTextColor(onSurface)
            isChecked = VideoBlurProcessor.overlayTracking
        }
        val overlayHint = TextView(this).apply {
            text = "Keeps blurring moving things around and behind static banners, text and " +
                "translucent GUI. Opaque overlays stay sharp; translucent ones get partial blur."
            setTextColor(onSurfaceVariant)
            textSize = 12f
        }
        fineSwitch = SwitchCompat(this).apply {
            text = "Fine detail"
            setTextColor(onSurface)
            isChecked = VideoBlurProcessor.fineDetail
        }
        val fineHint = TextView(this).apply {
            text = "Blurs small, fast, low-contrast detail such as asphalt, grass or gravel " +
                "(for example in racing footage). Slower preview and export."
            setTextColor(onSurfaceVariant)
            textSize = 12f
        }
        fastSwitch = SwitchCompat(this).apply {
            text = "Fast motion"
            setTextColor(onSurface)
            isChecked = VideoBlurProcessor.fastMotion
        }
        val fastHint = TextView(this).apply {
            text = "Blurs very fast motion such as the ground rushing past when moving forward or " +
                "zooming (radial blur) and hard pans, which would otherwise stay sharp."
            setTextColor(onSurfaceVariant)
            textSize = 12f
        }
        content.addView(overlaySwitch, labelParams(top = 16.dp()))
        content.addView(overlayHint, labelParams(top = 2.dp()))
        content.addView(fineSwitch, labelParams(top = 12.dp()))
        content.addView(fineHint, labelParams(top = 2.dp()))
        content.addView(fastSwitch, labelParams(top = 12.dp()))
        content.addView(fastHint, labelParams(top = 2.dp()))

        // Buttons
        selectButton = MaterialButton(this).apply {
            text = "Select Video"
            setOnClickListener { pickVideo.launch(arrayOf("video/*")) }
        }
        exportButton = MaterialButton(this).apply {
            text = "Export RSMB Video"
            setOnClickListener { onExportClicked() }
        }
        progress = LinearProgressIndicator(this).apply {
            max = 100
            isIndeterminate = false
            setProgressCompat(0, false)
            visibility = View.INVISIBLE
        }
        content.addView(selectButton, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = 16.dp() })
        content.addView(exportButton, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = 8.dp() })
        content.addView(progress, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = 12.dp() })

        progressText = TextView(this).apply {
            setTextColor(onSurface)
            text = ""
            visibility = View.GONE
        }
        content.addView(progressText, labelParams(top = 6.dp()))

        logView = TextView(this).apply {
            setTextColor(onSurfaceVariant)
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setTextIsSelectable(true)
            setBackgroundColor(surfaceVariant)
            setPadding(8.dp(), 8.dp(), 8.dp(), 8.dp())
            text = "Diagnostics log will appear here."
        }
        content.addView(logView, labelParams(top = 12.dp()))

        val scroll = ScrollView(this).apply { isFillViewport = true }
        scroll.addView(content, ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ))
        root.addView(scroll, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f
        ))
        setContentView(root)

        // Listeners
        timelineSlider.addOnChangeListener { _, _, fromUser ->
            updateLabels()
            if (fromUser) schedulePreview()
        }
        val paramListener = Slider.OnChangeListener { _, _, fromUser ->
            updateLabels()
            if (fromUser) schedulePreview()
        }
        blurSlider.addOnChangeListener(paramListener)
        sensitivitySlider.addOnChangeListener(paramListener)
        samplesSlider.addOnChangeListener(paramListener)
        overlaySwitch.setOnCheckedChangeListener { _, checked ->
            VideoBlurProcessor.overlayTracking = checked
            schedulePreview(immediate = true)
        }
        fineSwitch.setOnCheckedChangeListener { _, checked ->
            VideoBlurProcessor.fineDetail = checked
            schedulePreview(immediate = true)
        }
        fastSwitch.setOnCheckedChangeListener { _, checked ->
            VideoBlurProcessor.fastMotion = checked
            schedulePreview(immediate = true)
        }
    }

    private fun label(color: Int) = TextView(this).apply { setTextColor(color) }

    private fun labelParams(top: Int) = LinearLayout.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
    ).apply { topMargin = top }

    private fun sliderParams() = LinearLayout.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
    )

    private fun updateLabels() {
        timelineLabel.text = "Timeline: ${formatTime(timelineSlider.value.toLong())} / ${formatTime(durationMs)}"
        blurLabel.text = "Blur Amount: %.2f".format(Locale.US, blurSlider.value)
        sensitivityLabel.text = "Sensitivity: %.2f".format(Locale.US, sensitivitySlider.value)
        samplesLabel.text = "Samples: ${samplesSlider.value.roundToInt()}"
    }

    private fun formatTime(ms: Long): String {
        val totalSec = ms / 1000
        val millis = ms % 1000
        return "%d:%02d.%03d".format(Locale.US, totalSec / 60, totalSec % 60, millis)
    }

    private fun setControlsEnabled(hasVideo: Boolean) {
        val enabled = hasVideo && !exporting
        timelineSlider.isEnabled = enabled
        blurSlider.isEnabled = !exporting
        sensitivitySlider.isEnabled = !exporting
        samplesSlider.isEnabled = !exporting
        overlaySwitch.isEnabled = !exporting
        fineSwitch.isEnabled = !exporting
        fastSwitch.isEnabled = !exporting
        selectButton.isEnabled = !exporting
        exportButton.isEnabled = enabled
    }

    private fun snack(message: String) {
        Snackbar.make(root, message, Snackbar.LENGTH_LONG).show()
    }

    /** Thread-safe: VideoBlurProcessor calls onLog from its worker thread. */
    private fun appendLog(line: String) {
        runOnUiThread {
            logBuffer.append(line).append('\n')
            if (logBuffer.length > 30_000) logBuffer.delete(0, logBuffer.length - 24_000)
            logView.text = logBuffer
        }
    }

    // ------------------------------------------------------------------------------------
    // Video selection + preview
    // ------------------------------------------------------------------------------------

    private fun onVideoSelected(uri: Uri) {
        runCatching {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        lifecycleScope.launch {
            val duration = withContext(Dispatchers.IO) { readDurationMs(uri) }
            if (duration <= 0L) {
                snack("Could not read this video.")
                return@launch
            }
            videoUri = uri
            durationMs = duration
            timelineSlider.valueFrom = 0f
            timelineSlider.valueTo = duration.toFloat().coerceAtLeast(1f)
            timelineSlider.value = 0f
            previewHint.visibility = View.GONE
            setControlsEnabled(true)
            updateLabels()
            schedulePreview(immediate = true)
        }
    }

    private fun readDurationMs(uri: Uri): Long {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(this, uri)
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
        } catch (e: Exception) {
            0L
        } finally {
            runCatching { retriever.release() }
        }
    }

    private fun schedulePreview(immediate: Boolean = false) {
        val uri = videoUri ?: return
        val position = timelineSlider.value.toLong()
        val blur = blurSlider.value
        val sensitivity = sensitivitySlider.value
        val samples = samplesSlider.value.roundToInt()
        VideoBlurProcessor.overlayTracking = overlaySwitch.isChecked
        VideoBlurProcessor.fineDetail = fineSwitch.isChecked
        VideoBlurProcessor.fastMotion = fastSwitch.isChecked

        previewJob?.cancel()
        previewJob = lifecycleScope.launch {
            if (!immediate) delay(150) // debounce while scrubbing
            try {
                val bmp = VideoBlurProcessor.renderSinglePreviewFrame(
                    this@MainActivity, uri, position, blur, sensitivity, samples,
                    onLog = { line -> appendLog(line) }
                )
                preview.setImageBitmap(bmp)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                snack("Preview failed: ${e.message ?: e.javaClass.simpleName}")
            }
        }
    }

    // ------------------------------------------------------------------------------------
    // Export
    // ------------------------------------------------------------------------------------

    private fun onExportClicked() {
        if (videoUri == null || exporting) return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE)
            != PackageManager.PERMISSION_GRANTED
        ) {
            requestLegacyStorage.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE)
            return
        }
        startExport()
    }

    private fun startExport() {
        val uri = videoUri ?: return
        val blur = blurSlider.value
        val sensitivity = sensitivitySlider.value
        val samples = samplesSlider.value.roundToInt()
        VideoBlurProcessor.overlayTracking = overlaySwitch.isChecked
        VideoBlurProcessor.fineDetail = fineSwitch.isChecked
        VideoBlurProcessor.fastMotion = fastSwitch.isChecked

        previewJob?.cancel()
        exporting = true
        setControlsEnabled(true)
        progress.visibility = View.VISIBLE
        progress.setProgressCompat(0, false)
        progressText.visibility = View.VISIBLE
        progressText.text = "Starting export..."
        logBuffer.setLength(0)
        logView.text = ""

        lifecycleScope.launch {
            val temp = File(cacheDir, "rsmb_export_${System.currentTimeMillis()}.mp4")
            try {
                VideoBlurProcessor.processVideo(
                    this@MainActivity, uri, temp, blur, sensitivity, samples,
                    onProgress = { percent, status ->
                        runOnUiThread {
                            progress.setProgressCompat(percent.coerceIn(0, 100), true)
                            progressText.text = status
                        }
                    },
                    onFramePreview = { bmp ->
                        // Live frame straight from the shader; the bitmap is ours to keep.
                        runOnUiThread { preview.setImageBitmap(bmp) }
                    },
                    onLog = { line -> appendLog(line) }
                )
                val saved = withContext(Dispatchers.IO) { saveToGallery(temp) }
                progress.setProgressCompat(100, true)
                snack("Saved to Movies/OpenVectorBlur: $saved")
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // The processor already logged the failing step + full stack trace via onLog.
                Log.e("OpenVectorBlur", "Export failed", e)
                progressText.text = "Export failed: ${e.message ?: e.javaClass.simpleName}"
                snack("Export failed: ${e.message ?: e.javaClass.simpleName} (see log below)")
            } finally {
                withContext(Dispatchers.IO) { runCatching { temp.delete() } }
                exporting = false
                progress.visibility = View.INVISIBLE
                setControlsEnabled(videoUri != null)
            }
        }
    }

    /** Inserts the MP4 into MediaStore.Video (Movies/OpenVectorBlur) and returns its display name. */
    @Suppress("DEPRECATION")
    private fun saveToGallery(source: File): String {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val displayName = "OpenVectorBlur_$stamp.mp4"
        val resolver = contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.DATE_ADDED, System.currentTimeMillis() / 1000)
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/OpenVectorBlur")
            values.put(MediaStore.Video.Media.IS_PENDING, 1)
            val collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            val item = resolver.insert(collection, values)
                ?: throw IllegalStateException("MediaStore insert failed")
            try {
                resolver.openOutputStream(item)?.use { out ->
                    source.inputStream().use { it.copyTo(out) }
                } ?: throw IllegalStateException("Could not open MediaStore output stream")
                val done = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
                resolver.update(item, done, null, null)
            } catch (e: Exception) {
                runCatching { resolver.delete(item, null, null) }
                throw e
            }
        } else {
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES),
                "OpenVectorBlur"
            )
            if (!dir.exists() && !dir.mkdirs()) throw IllegalStateException("Could not create ${dir.path}")
            val target = File(dir, displayName)
            source.copyTo(target, overwrite = true)
            values.put(MediaStore.Video.Media.DATA, target.absolutePath)
            resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("MediaStore insert failed")
        }
        return displayName
    }
}
