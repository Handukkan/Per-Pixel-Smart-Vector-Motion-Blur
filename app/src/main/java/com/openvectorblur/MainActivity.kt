package com.openvectorblur

import android.Manifest
import android.annotation.SuppressLint
import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Typeface
import android.graphics.drawable.RippleDrawable
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.transition.AutoTransition
import android.transition.TransitionManager
import android.util.Log
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.DrawableRes
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.progressindicator.CircularProgressIndicator
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.slider.LabelFormatter
import com.google.android.material.slider.Slider
import com.google.android.material.snackbar.Snackbar
import com.hikkiv.openvectorblur.R
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.roundToInt

private const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
private const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT

/**
 * The app's only screen. All UI is built in code (no XML layouts). Everything that touches the
 * processing pipeline goes through exactly the same VideoBlurProcessor calls as before:
 * the three engine switches, renderSinglePreviewFrame() and processVideo().
 */
class MainActivity : AppCompatActivity() {

    private companion object {
        // Lives as long as the process, so a recreated screen keeps the user's switch choices.
        var engineDefaultsApplied = false
    }

    private data class Preset(val name: String, val blur: Float, val sensitivity: Float, val samples: Int)
    private data class SavedVideo(val name: String, val uri: Uri)

    // Quick starting points. They only move the three sliders; nothing else changes.
    private val presets = listOf(
        Preset("Subtle", 0.30f, 0.75f, 12),
        Preset("Cinematic", 0.50f, 0.75f, 16),
        Preset("Heavy", 1.00f, 0.75f, 24)
    )
    private val chipPresets = HashMap<Int, Preset>()

    // Layout
    private lateinit var root: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var contentColumn: LinearLayout
    private lateinit var previewHost: LinearLayout
    private lateinit var previewFrame: FrameLayout
    private lateinit var fastEngineNote: TextView
    private lateinit var bottomBar: LinearLayout

    // Preview
    private lateinit var previewImage: ImageView
    private lateinit var emptyState: View
    private lateinit var badge: TextView
    private lateinit var timecodePill: TextView
    private lateinit var compareHint: TextView
    private lateinit var previewBusy: View

    // Controls
    private lateinit var timelineSlider: Slider
    private lateinit var timelineLabel: TextView
    private lateinit var presetGroup: MaterialButtonToggleGroup
    private lateinit var blurSlider: Slider
    private lateinit var blurPill: TextView
    private lateinit var sensitivitySlider: Slider
    private lateinit var sensitivityPill: TextView
    private lateinit var samplesSlider: Slider
    private lateinit var samplesPill: TextView
    private lateinit var overlaySwitch: MaterialSwitch
    private lateinit var fineSwitch: MaterialSwitch
    private lateinit var fastSwitch: MaterialSwitch
    private lateinit var smoothSwitch: MaterialSwitch
    private lateinit var fastEngineSwitch: MaterialSwitch

    // Bottom bar
    private lateinit var actionRow: View
    private lateinit var selectButton: MaterialButton
    private lateinit var exportButton: GradientButton
    private lateinit var exportPanel: View
    private lateinit var percentText: TextView
    private lateinit var statusText: TextView
    private lateinit var progress: LinearProgressIndicator
    private lateinit var cancelButton: MaterialButton

    // Result + diagnostics
    private lateinit var resultCard: View
    private lateinit var resultName: TextView
    private lateinit var logView: TextView
    private lateinit var logBody: View
    private lateinit var logChevron: ImageView
    private lateinit var diagnosticsCard: View
    private val logBuffer = StringBuilder()

    // State
    private var videoUri: Uri? = null
    private var durationMs: Long = 0L
    private var previewJob: Job? = null
    private var previewToken = 0
    private var exportJob: Job? = null
    private var exporting = false
    private var applyingPreset = false
    private var logExpanded = false
    private var savedVideo: SavedVideo? = null

    // Hold-to-compare
    private var blurredBitmap: Bitmap? = null
    private var blurredAtMs = -1L
    private var originalBitmap: Bitmap? = null
    private var originalAtMs = -1L
    private var originalJob: Job? = null
    private var comparing = false
    private var compareHintDone = false

    private val pickVideo = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) onVideoSelected(uri)
    }

    private val requestLegacyStorage =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startExport() else snack("Storage permission is required to save to the Gallery.")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        // Dark palette defined in res/values/themes.xml (the manifest theme stays as it was).
        setTheme(R.style.Theme_OpenVectorBlur)
        super.onCreate(savedInstanceState)
        @Suppress("DEPRECATION")
        run {
            window.statusBarColor = Palette.bg
            window.navigationBarColor = Palette.card
        }
        if (!engineDefaultsApplied) {
            engineDefaultsApplied = true
            VideoBlurProcessor.overlayTracking = false
            VideoBlurProcessor.fineDetail = false
            VideoBlurProcessor.fastMotion = true
            VideoBlurProcessor.smoothLook = true
            VideoBlurProcessor.fastEngine = true
        }
        buildUi()
        updateLabels()
        renderState()
        refreshPreviewImage()
    }

    override fun onStart() {
        super.onStart()
    }

    override fun onStop() {
        super.onStop()
    }

    // ------------------------------------------------------------------------------------
    // UI construction
    // ------------------------------------------------------------------------------------

    private fun buildUi() {
        root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Palette.bg)
            fitsSystemWindows = true
        }

        scroll = ScrollView(this).apply {
            isFillViewport = true
            isVerticalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
        }
        contentColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(8), dp(16), dp(20))
        }
        scroll.addView(contentColumn, ViewGroup.LayoutParams(MATCH, WRAP))
        root.addView(scroll, LinearLayout.LayoutParams(MATCH, 0, 1f))
        root.addView(buildBottomBar(), LinearLayout.LayoutParams(MATCH, WRAP))
        setContentView(root)

        val header = buildHeader()
        val previewCard = buildPreviewCard()
        resultCard = buildResultCard()
        val timelineCard = buildTimelineCard()
        val lookCard = buildLookCard()
        val engineCard = buildEngineCard()
        val screenCard = buildScreenCard()
        diagnosticsCard = buildDiagnosticsCard()

        // The header never scrolls. renderState() pins previewHost below it once a video is loaded.
        header.setPadding(dp(20), dp(8), dp(12), dp(8))
        root.addView(header, 0, LinearLayout.LayoutParams(MATCH, WRAP))
        previewHost = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        previewHost.addView(previewCard, columnParams(0))
        previewHost.addView(timelineCard, columnParams(8))
        contentColumn.addView(previewHost, columnParams(0))
        contentColumn.addView(resultCard, columnParams(12))
        contentColumn.addView(lookCard, columnParams(12))
        contentColumn.addView(engineCard, columnParams(12))
        contentColumn.addView(screenCard, columnParams(12))
        contentColumn.addView(diagnosticsCard, columnParams(12))

        // Cinematic matches the slider defaults, so selecting it does not change anything.
        applyingPreset = true
        presetGroup.check(chipPresets.entries.first { it.value.name == "Cinematic" }.key)
        applyingPreset = false

    }

    private fun columnParams(top: Int) = LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = dp(top) }

    private fun buildHeader(): View {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(4), dp(12), 0, dp(8))
        }

        val name = "OpenVectorBlur"
        val title = TextView(this).apply {
            text = name
            type(com.google.android.material.R.style.TextAppearance_Material3_TitleLarge, Palette.text)
        }
        val subtitle = TextView(this).apply {
            text = "Per-pixel vector motion blur"
            type(com.google.android.material.R.style.TextAppearance_Material3_BodyMedium, Palette.textDim)
        }
        val titles = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(title)
            addView(subtitle)
        }
        row.addView(titles, LinearLayout.LayoutParams(0, WRAP, 1f))

        val credits = iconAction(R.drawable.ic_info, "Credits") {
            startActivity(Intent(this, CreditsActivity::class.java))
        }
        row.addView(credits, LinearLayout.LayoutParams(dp(48), dp(48)))

        return row
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun buildPreviewCard(): View {
        val card = sectionCard()
        val frame = FrameLayout(this).apply {
            previewFrame = this
            minimumHeight = dp(240)
            setBackgroundColor(Palette.well)
        }

        previewImage = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            adjustViewBounds = true
            maxHeight = dp(420)
            contentDescription = "Motion blur preview"
            visibility = View.GONE
        }
        frame.addView(previewImage, FrameLayout.LayoutParams(MATCH, WRAP, Gravity.CENTER))

        // Empty state: a dashed drop-zone that opens the picker.
        val dashed = roundedBackground(Palette.well, 16f)
        val badgeCircle = FrameLayout(this).apply {
            background = roundedBackground(Palette.cardHi, 30f)
        }
        badgeCircle.addView(
            ImageView(this).apply {
                setImageResource(R.drawable.ic_video)
                setColorFilter(Palette.text)
            },
            FrameLayout.LayoutParams(dp(28), dp(28), Gravity.CENTER)
        )
        emptyState = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            // MATCH_PARENT alone wraps the content inside a ScrollView, leaving it stuck at the top.
            // 240dp frame minus the 12dp margins.
            minimumHeight = dp(216)
            background = dashed
            isClickable = true
            isFocusable = true
            contentDescription = "Select a video"
            setOnClickListener { pickVideo.launch(arrayOf("video/*")) }
            addView(badgeCircle, LinearLayout.LayoutParams(dp(60), dp(60)))
            addView(TextView(context).apply {
                text = "Select a video"
                type(com.google.android.material.R.style.TextAppearance_Material3_TitleMedium, Palette.text)
            }, LinearLayout.LayoutParams(WRAP, WRAP).apply { topMargin = dp(14) })
            addView(TextView(context).apply {
                text = "Pick a clip to preview the motion blur"
                type(com.google.android.material.R.style.TextAppearance_Material3_BodyMedium, Palette.textDim)
                gravity = Gravity.CENTER
                setTextColor(Palette.textDim)
            }, LinearLayout.LayoutParams(WRAP, WRAP).apply { topMargin = dp(4) })
        }
        frame.addView(emptyState, FrameLayout.LayoutParams(MATCH, MATCH).apply {
            setMargins(dp(12), dp(12), dp(12), dp(12))
        })

        // Overlays
        badge = pill("Blurred", Palette.accent).apply { visibility = View.GONE }
        frame.addView(badge, FrameLayout.LayoutParams(WRAP, WRAP, Gravity.TOP or Gravity.START).apply {
            setMargins(dp(12), dp(12), 0, 0)
        })
        timecodePill = pill("0:00.000", Palette.text).apply {
            fontFeatureSettings = "tnum"
            visibility = View.GONE
        }
        frame.addView(timecodePill, FrameLayout.LayoutParams(WRAP, WRAP, Gravity.BOTTOM or Gravity.START).apply {
            setMargins(dp(12), 0, 0, dp(12))
        })
        compareHint = pill("Hold to compare", Palette.textDim).apply { visibility = View.GONE }
        frame.addView(compareHint, FrameLayout.LayoutParams(WRAP, WRAP, Gravity.BOTTOM or Gravity.END).apply {
            setMargins(0, 0, dp(12), dp(12))
        })

        val spinner = CircularProgressIndicator(this).apply {
            isIndeterminate = true
            indicatorSize = dp(20)
            trackThickness = dp(3)
            setIndicatorColor(Palette.accent)
        }
        previewBusy = FrameLayout(this).apply {
            background = roundedBackground(withAlpha(Palette.bg, 0xCC), 16f)
            visibility = View.GONE
            addView(spinner, FrameLayout.LayoutParams(dp(20), dp(20), Gravity.CENTER))
        }
        frame.addView(previewBusy, FrameLayout.LayoutParams(dp(32), dp(32), Gravity.TOP or Gravity.END).apply {
            setMargins(0, dp(12), dp(12), 0)
        })

        // Press and hold to see the untouched frame; release to go back to the blur.
        frame.setOnTouchListener { v, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    if (canCompare()) {
                        v.parent?.requestDisallowInterceptTouchEvent(true)
                        startCompare()
                        true
                    } else false
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    if (comparing) {
                        stopCompare()
                        true
                    } else false
                }
                else -> comparing
            }
        }

        card.addView(frame, FrameLayout.LayoutParams(MATCH, WRAP))
        return card
    }

    private fun pill(label: String, color: Int) = TextView(this).apply {
        text = label
        type(com.google.android.material.R.style.TextAppearance_Material3_LabelMedium, color)
        setPadding(dp(10), dp(5), dp(10), dp(5))
        background = roundedBackground(withAlpha(Palette.bg, 0xCC), 12f)
    }

    private fun buildResultCard(): View {
        val card = sectionCard()
        card.visibility = View.GONE
        val body = cardBody(card)

        val top = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val tick = FrameLayout(this).apply {
            background = roundedBackground(Palette.ok, 22f)
            addView(
                ImageView(context).apply {
                    setImageResource(R.drawable.ic_check)
                    setColorFilter(Palette.onAccent)
                },
                FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER)
            )
        }
        top.addView(tick, LinearLayout.LayoutParams(dp(44), dp(44)))

        resultName = TextView(this).apply {
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setTextColor(Palette.textDim)
        }
        val texts = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(TextView(context).apply {
                text = "Export complete"
                type(com.google.android.material.R.style.TextAppearance_Material3_TitleMedium, Palette.text)
                setTextColor(Palette.text)
            })
            addView(resultName)
            addView(TextView(context).apply {
                text = "Saved to Movies/OpenVectorBlur"
                textSize = 12f
                setTextColor(Palette.textDim)
            })
        }
        top.addView(texts, LinearLayout.LayoutParams(0, WRAP, 1f).apply { marginStart = dp(14) })
        body.addView(top)

        val play = tonalButton("Play", R.drawable.ic_play).apply {
            setOnClickListener { openSaved() }
        }
        val share = outlinedButton("Share", R.drawable.ic_share).apply {
            setOnClickListener { shareSaved() }
        }
        val buttons = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        buttons.addView(play, LinearLayout.LayoutParams(0, WRAP, 1f))
        buttons.addView(share, LinearLayout.LayoutParams(0, WRAP, 1f).apply { marginStart = dp(10) })
        body.addView(buttons, columnParams(16))
        return card
    }

    private fun buildTimelineCard(): View {
        val card = sectionCard()
        val body = cardBody(card)

        timelineLabel = TextView(this).apply {
            type(com.google.android.material.R.style.TextAppearance_Material3_LabelLarge, Palette.textDim)
            fontFeatureSettings = "tnum"
        }
        val head = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(sectionLabel("Timeline"), LinearLayout.LayoutParams(0, WRAP, 1f))
            addView(timelineLabel)
        }
        body.addView(head)

        timelineSlider = Slider(this).apply {
            valueFrom = 0f
            valueTo = 1f
            value = 0f
            stepSize = 0f
            styleSlider(this)
        }
        body.addView(timelineSlider, columnParams(4))
        timelineSlider.addOnChangeListener { _, _, fromUser ->
            updateLabels()
            if (fromUser) schedulePreview()
        }
        return card
    }

    private fun buildLookCard(): View {
        val card = sectionCard()
        val body = cardBody(card)
        body.addView(sectionLabel("Look"))

        // Presets
        presetGroup = MaterialButtonToggleGroup(this).apply {
            isSingleSelection = true
            isSelectionRequired = false
        }
        val states = arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf())
        for (preset in presets) {
            val segment = MaterialButton(this, null, com.google.android.material.R.attr.materialButtonOutlinedStyle).apply {
                id = View.generateViewId()
                text = preset.name
                isAllCaps = false
                isCheckable = true
                maxLines = 1
                minWidth = 0
                setPadding(dp(8), 0, dp(8), 0)
                cornerRadius = dp(24)
                iconSize = dp(18)
                iconPadding = dp(6)
                iconGravity = MaterialButton.ICON_GRAVITY_TEXT_START
                iconTint = ColorStateList.valueOf(Palette.text)
                setTextColor(Palette.text)
                backgroundTintList = ColorStateList(states, intArrayOf(Palette.selected, android.graphics.Color.TRANSPARENT))
                strokeColor = ColorStateList.valueOf(Palette.outline)
                strokeWidth = dp(1)
            }
            chipPresets[segment.id] = preset
            presetGroup.addView(segment, LinearLayout.LayoutParams(0, dp(48), 1f))
        }
        presetGroup.addOnButtonCheckedListener { group, id, checked ->
            // The checkmark follows the selection, including programmatic changes.
            group.findViewById<MaterialButton>(id).setIconResource(if (checked) R.drawable.ic_check else 0)
            if (checked && !applyingPreset) chipPresets[id]?.let { applyPreset(it) }
        }
        body.addView(presetGroup, columnParams(12))

        // Sliders
        blurPill = valuePill()
        blurSlider = Slider(this).apply {
            valueFrom = 0f; valueTo = 1.5f; value = 0.5f; stepSize = 0f
            styleSlider(this)
        }
        sensitivityPill = valuePill()
        sensitivitySlider = Slider(this).apply {
            valueFrom = 0f; valueTo = 1f; value = 0.75f; stepSize = 0f
            styleSlider(this)
        }
        samplesPill = valuePill()
        samplesSlider = Slider(this).apply {
            valueFrom = 8f; valueTo = 32f; value = 16f; stepSize = 1f
            styleSlider(this)
        }
        body.addView(
            paramRow("Blur Amount", "Scales the blur length, like shutter angle", blurSlider, blurPill),
            columnParams(18)
        )
        body.addView(
            paramRow("Sensitivity", "How strictly motion vectors are accepted", sensitivitySlider, sensitivityPill),
            columnParams(14)
        )
        body.addView(
            paramRow("Samples", "More is smoother but slower to render", samplesSlider, samplesPill),
            columnParams(14)
        )

        val paramListener = Slider.OnChangeListener { _, _, fromUser ->
            updateLabels()
            if (fromUser) {
                // A hand-tuned value no longer matches a preset.
                if (!applyingPreset) clearPresetSelection()
                schedulePreview()
            }
        }
        blurSlider.addOnChangeListener(paramListener)
        sensitivitySlider.addOnChangeListener(paramListener)
        samplesSlider.addOnChangeListener(paramListener)
        return card
    }

    private fun buildEngineCard(): View {
        val card = sectionCard()
        val body = cardBody(card)
        body.addView(sectionLabel("Motion engine"))

        overlaySwitch = MaterialSwitch(this).apply { m3Style(); isChecked = VideoBlurProcessor.overlayTracking }
        fineSwitch = MaterialSwitch(this).apply { m3Style(); isChecked = VideoBlurProcessor.fineDetail }
        fastSwitch = MaterialSwitch(this).apply { m3Style(); isChecked = VideoBlurProcessor.fastMotion }
        smoothSwitch = MaterialSwitch(this).apply { m3Style(); isChecked = VideoBlurProcessor.smoothLook }
        fastEngineSwitch = MaterialSwitch(this).apply { m3Style(); isChecked = VideoBlurProcessor.fastEngine }

        body.addView(
            optionRow(
                "Overlay tracking",
                "Blurs around static text and banners. Opaque overlays stay sharp, translucent ones blur partly.",
                overlaySwitch
            ),
            columnParams(14)
        )
        body.addView(divider(), dividerParams())
        body.addView(
            optionRow(
                "Fine detail",
                "Catches small, fast, faint detail like gravel or grass. Slower, and turns off Fast engine.",
                fineSwitch
            ),
            columnParams(0)
        )
        body.addView(divider(), dividerParams())
        body.addView(
            optionRow(
                "Fast motion",
                "Blurs hard pans, zooms and rushing ground that would otherwise stay sharp.",
                fastSwitch
            ),
            columnParams(0)
        )
        body.addView(divider(), dividerParams())
        body.addView(
            optionRow(
                "Smooth look",
                "Even blur with melted edges (NSMB style). Off gives a layered smear over still backgrounds.",
                smoothSwitch
            ),
            columnParams(0)
        )
        body.addView(divider(), dividerParams())
        body.addView(
            optionRow(
                "Fast engine",
                "Several times faster, same look. Turn off if tiny, fast objects lose blur. Turns off Fine detail. Overlay tracking stays full size.",
                fastEngineSwitch
            ),
            columnParams(0)
        )

        // Inline note on the dependency, shown while Smooth look is off.
        fastEngineNote = TextView(this).apply {
            text = "Requires Smooth look"
            type(com.google.android.material.R.style.TextAppearance_Material3_LabelMedium, Palette.text)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            background = roundedBackground(Palette.cardHi, 8f, Palette.stroke, 1)
        }
        body.addView(fastEngineNote, LinearLayout.LayoutParams(WRAP, WRAP).apply { topMargin = dp(8) })
        if (fastEngineSwitch.isChecked && !smoothSwitch.isChecked) {
            smoothSwitch.isChecked = true
            VideoBlurProcessor.smoothLook = true
        }
        fastEngineNote.visibility = if (smoothSwitch.isChecked) View.GONE else View.VISIBLE
        // Fine detail needs full-size frames, so it wins if both were somehow left on.
        if (fineSwitch.isChecked && fastEngineSwitch.isChecked) {
            fastEngineSwitch.isChecked = false
            VideoBlurProcessor.fastEngine = false
        }

        overlaySwitch.setOnCheckedChangeListener { _, checked ->
            VideoBlurProcessor.overlayTracking = checked
            schedulePreview(immediate = true)
        }
        fineSwitch.setOnCheckedChangeListener { _, checked ->
            VideoBlurProcessor.fineDetail = checked
            if (checked) fastEngineSwitch.isChecked = false
            schedulePreview(immediate = true)
        }
        fastSwitch.setOnCheckedChangeListener { _, checked ->
            VideoBlurProcessor.fastMotion = checked
            schedulePreview(immediate = true)
        }
        smoothSwitch.setOnCheckedChangeListener { _, checked ->
            VideoBlurProcessor.smoothLook = checked
            fastEngineNote.visibility = if (checked) View.GONE else View.VISIBLE
            if (!checked) fastEngineSwitch.isChecked = false
            schedulePreview(immediate = true)
        }
        fastEngineSwitch.setOnCheckedChangeListener { _, checked ->
            VideoBlurProcessor.fastEngine = checked
            if (checked) {
                smoothSwitch.isChecked = true
                fineSwitch.isChecked = false
            }
            schedulePreview(immediate = true)
        }
        return card
    }

    private fun buildScreenCard(): View {
        val card = sectionCard()
        val prefs = getPreferences(MODE_PRIVATE)
        val toggle = MaterialSwitch(this).apply { m3Style(); isChecked = prefs.getBoolean("keep_screen_on", false) }
        root.keepScreenOn = toggle.isChecked
        toggle.setOnCheckedChangeListener { _, checked ->
            root.keepScreenOn = checked
            prefs.edit().putBoolean("keep_screen_on", checked).apply()
        }
        cardBody(card).addView(
            optionRow(
                "Keep screen on",
                "Stops the screen from sleeping while this app is open, for example during a long export.",
                toggle
            )
        )
        return card
    }

    private fun buildDiagnosticsCard(): View {
        val card = sectionCard()
        val body = cardBody(card)

        val copy = iconAction(R.drawable.ic_copy, "Copy log") { copyLog() }
        logChevron = iconAction(R.drawable.ic_chevron_down, "Expand diagnostics") { setLogExpanded(!logExpanded) }
        val head = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            isClickable = true
            isFocusable = true
            setOnClickListener { setLogExpanded(!logExpanded) }
            addView(sectionLabel("Diagnostics"), LinearLayout.LayoutParams(0, WRAP, 1f))
            addView(copy, LinearLayout.LayoutParams(dp(48), dp(48)))
            addView(logChevron, LinearLayout.LayoutParams(dp(48), dp(48)).apply { marginStart = dp(8) })
        }
        body.addView(head)

        logView = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setTextColor(Palette.textDim)
            setTextIsSelectable(true)
            setPadding(dp(12), dp(12), dp(12), dp(12))
            background = roundedBackground(Palette.well, 14f, Palette.stroke, 1)
            text = "Diagnostics log will appear here."
        }
        logBody = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            addView(logView, columnParams(12))
        }
        body.addView(logBody)
        return card
    }

    private fun buildBottomBar(): View {
        val wrapper = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        wrapper.addView(View(this).apply { setBackgroundColor(Palette.stroke) }, LinearLayout.LayoutParams(MATCH, dp(1)))

        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Palette.card)
            setPadding(dp(16), dp(12), dp(16), dp(12))
        }
        wrapper.addView(bar, LinearLayout.LayoutParams(MATCH, WRAP))

        // Idle: Select / Change + Export
        selectButton = outlinedButton("Select", R.drawable.ic_video).apply {
            setOnClickListener { pickVideo.launch(arrayOf("video/*")) }
        }
        exportButton = GradientButton(this).apply {
            set("Export", R.drawable.ic_export)
            setOnClickListener { onExportClicked() }
        }
        actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(selectButton, LinearLayout.LayoutParams(WRAP, dp(56)))
            addView(exportButton, LinearLayout.LayoutParams(0, dp(56), 1f).apply { marginStart = dp(12) })
        }
        bar.addView(actionRow)

        // Exporting: percentage, status line, cancel and a progress bar
        percentText = TextView(this).apply {
            type(com.google.android.material.R.style.TextAppearance_Material3_HeadlineSmall, Palette.text)
            fontFeatureSettings = "tnum"
            text = "0%"
        }
        statusText = TextView(this).apply {
            textSize = 12f
            setTextColor(Palette.textDim)
            maxLines = 2
        }
        cancelButton = outlinedButton("Cancel", R.drawable.ic_close, Palette.danger).apply {
            minHeight = dp(44)
            setOnClickListener {
                isEnabled = false
                statusText.text = "Cancelling…"
                exportJob?.cancel()
            }
        }
        progress = LinearProgressIndicator(this).apply {
            max = 100
            isIndeterminate = false
            trackThickness = dp(8)
            trackCornerRadius = dp(4)
            setIndicatorColor(Palette.accent)
            trackColor = Palette.cardHi
            setProgressCompat(0, false)
        }
        val statusRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(percentText, LinearLayout.LayoutParams(WRAP, WRAP))
            addView(statusText, LinearLayout.LayoutParams(0, WRAP, 1f).apply {
                marginStart = dp(14)
                marginEnd = dp(10)
            })
            addView(cancelButton, LinearLayout.LayoutParams(WRAP, dp(44)))
        }
        exportPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            addView(statusRow)
            addView(progress, columnParams(12))
        }
        bar.addView(exportPanel)

        bottomBar = wrapper
        return wrapper
    }

    // ---- small builders ---------------------------------------------------------------

    private fun cardBody(card: ViewGroup): LinearLayout {
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(16), dp(18), dp(18))
        }
        card.addView(body, ViewGroup.LayoutParams(MATCH, WRAP))
        return body
    }

    private fun sectionLabel(label: String) = TextView(this).apply {
        text = label
        type(com.google.android.material.R.style.TextAppearance_Material3_TitleSmall, Palette.accent)
    }

    private fun valuePill() = TextView(this).apply {
        type(com.google.android.material.R.style.TextAppearance_Material3_LabelLarge, Palette.text)
        fontFeatureSettings = "tnum"
        setPadding(dp(10), dp(4), dp(10), dp(4))
        background = roundedBackground(Palette.cardHi, 8f)
    }

    private fun iconAction(@DrawableRes icon: Int, label: String, onClick: () -> Unit) = ImageView(this).apply {
        setImageResource(icon)
        setColorFilter(Palette.textDim)
        scaleType = ImageView.ScaleType.CENTER_INSIDE
        setPadding(dp(12), dp(12), dp(12), dp(12))
        background = RippleDrawable(
            ColorStateList.valueOf(withAlpha(Palette.text, 0x28)), null,
            roundedBackground(Palette.text, 24f)
        )
        contentDescription = label
        isClickable = true
        isFocusable = true
        setOnClickListener { onClick() }
    }

    private fun styleSlider(slider: Slider) {
        slider.labelBehavior = LabelFormatter.LABEL_GONE
        slider.trackHeight = dp(6)
        slider.thumbRadius = dp(11)
        slider.trackActiveTintList = ColorStateList.valueOf(Palette.accent)
        slider.trackInactiveTintList = ColorStateList.valueOf(Palette.cardHi)
        slider.thumbTintList = ColorStateList.valueOf(Palette.text)
        slider.haloTintList = ColorStateList.valueOf(withAlpha(Palette.accent, 0x30))
    }

    private fun paramRow(title: String, description: String, slider: Slider, pill: TextView): View =
        LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                addView(TextView(context).apply {
                    text = title
                    type(com.google.android.material.R.style.TextAppearance_Material3_TitleMedium, Palette.text)
                }, LinearLayout.LayoutParams(0, WRAP, 1f))
                addView(pill)
            })
            addView(TextView(context).apply {
                text = description
                body()
            }, columnParams(2))
            addView(slider, columnParams(2))
        }

    private fun optionRow(title: String, hint: String, toggle: MaterialSwitch): View =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            isClickable = true
            isFocusable = true
            setOnClickListener { if (toggle.isEnabled) toggle.toggle() }
            val texts = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                addView(TextView(context).apply {
                    text = title
                    type(com.google.android.material.R.style.TextAppearance_Material3_TitleMedium, Palette.text)
                })
                addView(TextView(context).apply {
                    text = hint
                    body()
                }, columnParams(2))
            }
            addView(texts, LinearLayout.LayoutParams(0, WRAP, 1f).apply { marginEnd = dp(24) })
            addView(toggle, LinearLayout.LayoutParams(WRAP, WRAP))
        }

    private fun divider() = View(this).apply { setBackgroundColor(Palette.stroke) }

    private fun dividerParams() = LinearLayout.LayoutParams(MATCH, dp(1)).apply {
        topMargin = dp(14)
        bottomMargin = dp(14)
    }

    private fun styledButton(label: String, @DrawableRes icon: Int, tint: Int, style: Int): MaterialButton =
        MaterialButton(this, null, style).apply {
            text = label
            setTextColor(tint)
            this.icon = ContextCompat.getDrawable(context, icon)
            iconTint = ColorStateList.valueOf(tint)
            iconGravity = MaterialButton.ICON_GRAVITY_TEXT_START
            iconPadding = dp(8)
            cornerRadius = dp(28)
            insetTop = 0
            insetBottom = 0
            minHeight = dp(56)
            isAllCaps = false
        }

    private fun outlinedButton(label: String, @DrawableRes icon: Int, tint: Int = Palette.text): MaterialButton =
        styledButton(label, icon, tint, com.google.android.material.R.attr.materialButtonOutlinedStyle).apply {
            strokeColor = ColorStateList.valueOf(if (tint == Palette.text) Palette.stroke else withAlpha(tint, 0x90))
            strokeWidth = dp(1)
        }

    private fun tonalButton(label: String, @DrawableRes icon: Int): MaterialButton =
        styledButton(label, icon, Palette.text, com.google.android.material.R.attr.materialButtonStyle).apply {
            backgroundTintList = ColorStateList.valueOf(Palette.stroke)
        }

    // ---- labels + state ----------------------------------------------------------------

    private fun updateLabels() {
        val position = timelineSlider.value.toLong()
        timelineLabel.text = "${formatTime(position)} / ${formatTime(durationMs)}"
        timecodePill.text = formatTime(position)
        blurPill.text = "%.2f".format(Locale.US, blurSlider.value)
        sensitivityPill.text = "%.2f".format(Locale.US, sensitivitySlider.value)
        samplesPill.text = samplesSlider.value.roundToInt().toString()
    }

    private fun formatTime(ms: Long): String {
        val totalSec = ms / 1000
        val millis = ms % 1000
        return "%d:%02d.%03d".format(Locale.US, totalSec / 60, totalSec % 60, millis)
    }

    /** Applies enabled/visible state for "no video", "ready" and "exporting". */
    private fun renderState() {
        val hasVideo = videoUri != null
        val free = !exporting

        emptyState.visibility = if (hasVideo) View.GONE else View.VISIBLE
        previewImage.visibility = if (hasVideo) View.VISIBLE else View.GONE
        badge.visibility = if (hasVideo) View.VISIBLE else View.GONE
        timecodePill.visibility = if (hasVideo) View.VISIBLE else View.GONE
        compareHint.visibility = if (hasVideo && free && !compareHintDone) View.VISIBLE else View.GONE

        timelineSlider.isEnabled = hasVideo && free
        blurSlider.isEnabled = free
        sensitivitySlider.isEnabled = free
        samplesSlider.isEnabled = free
        for (i in 0 until presetGroup.childCount) presetGroup.getChildAt(i).isEnabled = free
        overlaySwitch.isEnabled = free
        fineSwitch.isEnabled = free
        fastSwitch.isEnabled = free
        smoothSwitch.isEnabled = free
        fastEngineSwitch.isEnabled = free

        presetGroup.alpha = if (free) 1f else 0.38f
        listOf(overlaySwitch, fineSwitch, fastSwitch, smoothSwitch, fastEngineSwitch)
            .forEach { it.alpha = if (free) 1f else 0.38f }
        placePreview(hasVideo)

        selectButton.text = if (hasVideo) "Change" else "Select"
        selectButton.isEnabled = free
        exportButton.isEnabled = hasVideo && free
        actionRow.visibility = if (free) View.VISIBLE else View.GONE
        exportPanel.visibility = if (free) View.GONE else View.VISIBLE
    }

    /**
     * Pins the preview and timeline under the top bar once a video is loaded. Short screens
     * (landscape, split screen) keep them scrolling so the settings stay reachable.
     */
    private fun placePreview(hasVideo: Boolean) {
        val screenDp = resources.configuration.screenHeightDp
        if (!hasVideo || screenDp < 600 || previewHost.parent === root) return
        contentColumn.removeView(previewHost)
        previewHost.setPadding(dp(16), 0, dp(16), dp(8))
        root.addView(previewHost, 1, LinearLayout.LayoutParams(MATCH, WRAP))

        // A fixed height keeps the settings from jumping when frames arrive.
        val height = dp((screenDp * 0.32f).roundToInt().coerceIn(190, 360))
        previewFrame.minimumHeight = height
        previewFrame.layoutParams = previewFrame.layoutParams.apply { this.height = height }
        previewImage.maxHeight = height
        previewImage.layoutParams = FrameLayout.LayoutParams(MATCH, MATCH, Gravity.CENTER)
    }

    private fun snack(message: String) {
        Snackbar.make(root, message, Snackbar.LENGTH_LONG)
            .setAnchorView(bottomBar)
            .setBackgroundTint(Palette.cardHi)
            .setTextColor(Palette.text)
            .show()
    }

    /** Thread-safe: VideoBlurProcessor calls onLog from its worker thread. */
    private fun appendLog(line: String) {
        runOnUiThread {
            logBuffer.append(line).append('\n')
            if (logBuffer.length > 30_000) logBuffer.delete(0, logBuffer.length - 24_000)
            logView.text = logBuffer
        }
    }

    private fun setLogExpanded(expanded: Boolean) {
        logExpanded = expanded
        TransitionManager.beginDelayedTransition(diagnosticsCard as ViewGroup, AutoTransition())
        logBody.visibility = if (expanded) View.VISIBLE else View.GONE
        logChevron.contentDescription = if (expanded) "Collapse diagnostics" else "Expand diagnostics"
        logChevron.animate().rotation(if (expanded) 180f else 0f).setDuration(200L).start()
    }

    private fun copyLog() {
        val text = if (logBuffer.isEmpty()) "(empty)" else logBuffer.toString()
        val clipboard = getSystemService(ClipboardManager::class.java)
        clipboard?.setPrimaryClip(ClipData.newPlainText("OpenVectorBlur log", text))
        snack("Log copied")
    }

    // ------------------------------------------------------------------------------------
    // Presets
    // ------------------------------------------------------------------------------------

    private fun applyPreset(preset: Preset) {
        applyingPreset = true
        blurSlider.value = preset.blur
        sensitivitySlider.value = preset.sensitivity
        samplesSlider.value = preset.samples.toFloat()
        applyingPreset = false
        updateLabels()
        schedulePreview(immediate = true)
    }

    private fun clearPresetSelection() {
        applyingPreset = true
        presetGroup.clearChecked()
        applyingPreset = false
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

            // Start fresh: no stale frames or result from the previous clip.
            comparing = false
            originalJob?.cancel()
            blurredBitmap = null
            blurredAtMs = -1L
            originalBitmap = null
            originalAtMs = -1L
            savedVideo = null
            resultCard.visibility = View.GONE
            previewImage.setImageDrawable(null)

            renderState()
            updateLabels()
            refreshPreviewImage()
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

    private fun syncEngineFlags() {
        VideoBlurProcessor.overlayTracking = overlaySwitch.isChecked
        VideoBlurProcessor.fineDetail = fineSwitch.isChecked
        VideoBlurProcessor.fastMotion = fastSwitch.isChecked
        VideoBlurProcessor.smoothLook = smoothSwitch.isChecked
        VideoBlurProcessor.fastEngine = fastEngineSwitch.isChecked
    }

    private fun schedulePreview(immediate: Boolean = false) {
        val uri = videoUri ?: return
        val position = timelineSlider.value.toLong()
        val blur = blurSlider.value
        val sensitivity = sensitivitySlider.value
        val samples = samplesSlider.value.roundToInt()
        syncEngineFlags()

        // The token lets a newer request own the spinner when an older one is cancelled.
        val token = ++previewToken
        previewBusy.visibility = View.VISIBLE
        previewJob?.cancel()
        previewJob = lifecycleScope.launch {
            try {
                if (!immediate) delay(150) // debounce while scrubbing
                val bmp = VideoBlurProcessor.renderSinglePreviewFrame(
                    this@MainActivity, uri, position, blur, sensitivity, samples,
                    onLog = { line -> appendLog(line) }
                )
                blurredBitmap = bmp
                blurredAtMs = position
                refreshPreviewImage()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                snack("Preview failed: ${e.message ?: e.javaClass.simpleName}")
            } finally {
                if (token == previewToken) previewBusy.visibility = View.GONE
            }
        }
    }

    /** Shows the blurred frame, or the untouched one while the user holds the preview. */
    private fun refreshPreviewImage() {
        if (exporting) {
            badge.text = "Live export"
            badge.setTextColor(Palette.accent)
            return // frames are pushed by processVideo's onFramePreview
        }
        val showOriginal = comparing && originalBitmap != null && originalAtMs == blurredAtMs
        previewImage.setImageBitmap(if (showOriginal) originalBitmap else blurredBitmap)
        badge.text = if (showOriginal) "Original" else "Blurred"
        badge.setTextColor(if (showOriginal) Palette.accent else Palette.accent)
    }

    // ---- hold to compare ---------------------------------------------------------------

    private fun canCompare() = videoUri != null && !exporting && blurredBitmap != null

    private fun startCompare() {
        comparing = true
        previewImage.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
        if (!compareHintDone) {
            compareHintDone = true
            compareHint.visibility = View.GONE
        }
        val uri = videoUri ?: return
        val at = blurredAtMs
        if (originalBitmap == null || originalAtMs != at) {
            originalJob?.cancel()
            originalJob = lifecycleScope.launch {
                val bmp = withContext(Dispatchers.IO) { loadOriginalFrame(uri, at) }
                if (bmp != null) {
                    originalBitmap = bmp
                    originalAtMs = at
                }
                if (comparing) refreshPreviewImage()
            }
        }
        refreshPreviewImage()
    }

    private fun stopCompare() {
        comparing = false
        refreshPreviewImage()
    }

    /** The source frame at [ms], shrunk to at most 1280 px on its long edge. Null if it can't be read. */
    private fun loadOriginalFrame(uri: Uri, ms: Long): Bitmap? {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(this, uri)
            val frame = retriever.getFrameAtTime(ms * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                ?: return null
            val longEdge = max(frame.width, frame.height)
            if (longEdge <= 1280) {
                frame
            } else {
                val scale = 1280f / longEdge
                Bitmap.createScaledBitmap(
                    frame,
                    (frame.width * scale).roundToInt().coerceAtLeast(1),
                    (frame.height * scale).roundToInt().coerceAtLeast(1),
                    true
                ).also { if (it !== frame) frame.recycle() }
            }
        } catch (e: Exception) {
            null
        } catch (e: OutOfMemoryError) {
            null
        } finally {
            runCatching { retriever.release() }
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
        syncEngineFlags()

        previewJob?.cancel()
        previewToken++
        previewBusy.visibility = View.GONE
        comparing = false
        exportButton.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)

        TransitionManager.beginDelayedTransition(bottomBar, AutoTransition())
        exporting = true
        renderState()
        refreshPreviewImage()
        resultCard.visibility = View.GONE
        cancelButton.isEnabled = true
        progress.setProgressCompat(0, false)
        percentText.text = "0%"
        statusText.text = "Starting export…"
        logBuffer.setLength(0)
        logView.text = ""

        exportJob = lifecycleScope.launch {
            val temp = File(cacheDir, "rsmb_export_${System.currentTimeMillis()}.mp4")
            var cancelled = false
            try {
                VideoBlurProcessor.processVideo(
                    this@MainActivity, uri, temp, blur, sensitivity, samples,
                    onProgress = { percent, status ->
                        runOnUiThread {
                            val p = percent.coerceIn(0, 100)
                            progress.setProgressCompat(p, true)
                            percentText.text = "$p%"
                            statusText.text = status
                        }
                    },
                    onFramePreview = { bmp ->
                        // Live frame straight from the shader; the bitmap is ours to keep.
                        runOnUiThread { previewImage.setImageBitmap(bmp) }
                    },
                    onLog = { line -> appendLog(line) }
                )
                val saved = withContext(Dispatchers.IO) { saveToGallery(temp) }
                progress.setProgressCompat(100, true)
                percentText.text = "100%"
                showResult(saved)
            } catch (e: CancellationException) {
                cancelled = true
                throw e
            } catch (e: Exception) {
                // The processor already logged the failing step + full stack trace via onLog.
                Log.e("OpenVectorBlur", "Export failed", e)
                snack("Export failed: ${e.message ?: e.javaClass.simpleName} (see diagnostics)")
                setLogExpanded(true)
                scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
            } finally {
                // The whole cleanup must be NonCancellable. Returning from a withContext that switches
                // dispatcher inside a cancelled job throws again and would skip the UI reset below.
                withContext(NonCancellable) {
                    withContext(Dispatchers.IO) { runCatching { temp.delete() } }
                    TransitionManager.beginDelayedTransition(bottomBar, AutoTransition())
                    exporting = false
                    exportJob = null
                    renderState()
                    refreshPreviewImage()
                    if (cancelled && !isDestroyed) snack("Export cancelled")
                }
            }
        }
    }

    private fun showResult(saved: SavedVideo) {
        savedVideo = saved
        resultName.text = saved.name
        resultCard.alpha = 0f
        resultCard.visibility = View.VISIBLE
        resultCard.animate().alpha(1f).setDuration(300L).start()
        scroll.post { scroll.smoothScrollTo(0, 0) }
    }

    private fun openSaved() {
        val video = savedVideo ?: return
        val intent = Intent(Intent.ACTION_VIEW)
            .setDataAndType(video.uri, "video/mp4")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try {
            startActivity(intent)
        } catch (e: ActivityNotFoundException) {
            snack("No app found to play this video.")
        }
    }

    private fun shareSaved() {
        val video = savedVideo ?: return
        val send = Intent(Intent.ACTION_SEND)
            .setType("video/mp4")
            .putExtra(Intent.EXTRA_STREAM, video.uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(send, "Share video"))
    }

    /** Inserts the MP4 into MediaStore.Video (Movies/OpenVectorBlur) and returns its name and Uri. */
    @Suppress("DEPRECATION")
    private fun saveToGallery(source: File): SavedVideo {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val displayName = "OpenVectorBlur_$stamp.mp4"
        val resolver = contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.DATE_ADDED, System.currentTimeMillis() / 1000)
        }

        val savedUri: Uri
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
            savedUri = item
        } else {
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES),
                "OpenVectorBlur"
            )
            if (!dir.exists() && !dir.mkdirs()) throw IllegalStateException("Could not create ${dir.path}")
            val target = File(dir, displayName)
            source.copyTo(target, overwrite = true)
            values.put(MediaStore.Video.Media.DATA, target.absolutePath)
            savedUri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("MediaStore insert failed")
        }
        return SavedVideo(displayName, savedUri)
    }
}
