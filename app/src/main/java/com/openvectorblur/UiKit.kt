package com.openvectorblur

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.graphics.drawable.StateListDrawable
import android.util.TypedValue
import android.view.Gravity
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.annotation.DrawableRes
import androidx.core.content.ContextCompat
import androidx.core.graphics.ColorUtils
import androidx.core.widget.TextViewCompat
import com.google.android.material.card.MaterialCardView
import com.google.android.material.materialswitch.MaterialSwitch
import com.hikkiv.openvectorblur.R
import kotlin.math.roundToInt

/**
 * UI-only helpers for MainActivity: palette, dp helpers, the primary button. Nothing in here touches the processing pipeline.
 */
internal object Palette {
    val bg = Color.parseColor("#111114")        // surface
    val well = Color.parseColor("#0C0C0F")      // surfaceContainerLowest
    val card = Color.parseColor("#1C1C20")      // surfaceContainer
    val cardHi = Color.parseColor("#29292E")    // surfaceContainerHigh
    val selected = Color.parseColor("#3D3E46")  // secondaryContainer
    val stroke = Color.parseColor("#37383E")    // outlineVariant
    val outline = Color.parseColor("#8E9099")   // outline
    val text = Color.parseColor("#E4E2E6")      // onSurface
    val textDim = Color.parseColor("#B0B2BA")   // onSurfaceVariant
    val accent = Color.parseColor("#E2E2E8")    // primary
    val ok = Color.parseColor("#8FB89C")
    val danger = Color.parseColor("#D98880")
    val onAccent = Color.parseColor("#1A1C1E")  // onPrimary
}

internal fun TextView.type(appearance: Int, color: Int) {
    TextViewCompat.setTextAppearance(this, appearance)
    setTextColor(color)
}

/** bodyMedium in onSurfaceVariant: 14sp on a 20sp line. */
internal fun TextView.body() {
    type(com.google.android.material.R.style.TextAppearance_Material3_BodyMedium, Palette.textDim)
    val line = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 20f, resources.displayMetrics)
    TextViewCompat.setLineHeight(this, line.roundToInt())
}

/** Monochrome M3 switch with a checkmark in the thumb when on. */
internal fun MaterialSwitch.m3Style() {
    val checked = intArrayOf(android.R.attr.state_checked)
    val states = arrayOf(checked, intArrayOf())
    fun colors(on: Int, off: Int) = ColorStateList(states, intArrayOf(on, off))

    thumbTintList = colors(Palette.onAccent, Palette.outline)
    trackTintList = colors(Palette.accent, Palette.cardHi)
    trackDecorationTintList = colors(Color.TRANSPARENT, Palette.outline)
    thumbIconDrawable = StateListDrawable().apply {
        addState(checked, ContextCompat.getDrawable(context, R.drawable.ic_check))
        addState(intArrayOf(), ColorDrawable(Color.TRANSPARENT))
    }
    thumbIconTintList = colors(Palette.accent, Color.TRANSPARENT)
}

internal fun Context.dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

internal fun Context.dpf(value: Float): Float = value * resources.displayMetrics.density

internal fun withAlpha(color: Int, alpha: Int): Int = ColorUtils.setAlphaComponent(color, alpha)

internal fun Context.roundedBackground(
    fill: Int,
    radiusDp: Float,
    strokeColor: Int = Color.TRANSPARENT,
    strokeDp: Int = 0
): GradientDrawable = GradientDrawable().apply {
    shape = GradientDrawable.RECTANGLE
    cornerRadius = dpf(radiusDp)
    setColor(fill)
    if (strokeDp > 0) setStroke(dp(strokeDp), strokeColor)
}

internal fun Context.sectionCard(): MaterialCardView = MaterialCardView(this).apply {
    radius = dpf(24f)
    setCardBackgroundColor(Palette.card)
    strokeColor = Palette.stroke
    strokeWidth = 0
    cardElevation = 0f
    maxCardElevation = 0f
}

/** Solid call-to-action button with an icon, a ripple and a dimmed disabled state. */
internal class GradientButton(context: Context) : LinearLayout(context) {

    private val iconView = ImageView(context)
    private val labelView = TextView(context)

    init {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER
        isClickable = true
        isFocusable = true
        minimumHeight = context.dp(56)
        setPadding(context.dp(20), 0, context.dp(20), 0)

        val shape = context.roundedBackground(Palette.accent, 28f)
        background = RippleDrawable(ColorStateList.valueOf(0x33000000), shape, null)

        iconView.setColorFilter(Palette.onAccent)
        labelView.apply {
            type(com.google.android.material.R.style.TextAppearance_Material3_TitleMedium, Palette.onAccent)
        }
        addView(iconView, LayoutParams(context.dp(22), context.dp(22)).apply {
            marginEnd = context.dp(10)
        })
        addView(labelView, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT))
    }

    fun set(label: CharSequence, @DrawableRes icon: Int) {
        labelView.text = label
        iconView.setImageResource(icon)
    }

    override fun setEnabled(enabled: Boolean) {
        super.setEnabled(enabled)
        alpha = if (enabled) 1f else 0.4f
    }
}
