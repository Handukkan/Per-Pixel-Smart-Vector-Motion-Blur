package com.openvectorblur

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.annotation.DrawableRes
import androidx.core.graphics.ColorUtils
import com.google.android.material.card.MaterialCardView
import kotlin.math.roundToInt

/**
 * UI-only helpers for MainActivity: palette, dp helpers, the primary button. Nothing in here touches the processing pipeline.
 */
internal object Palette {
    val bg = Color.parseColor("#0E0F11")
    val well = Color.parseColor("#0A0B0C")
    val card = Color.parseColor("#16171A")
    val cardHi = Color.parseColor("#202226")
    val stroke = Color.parseColor("#2C2F34")
    val text = Color.parseColor("#ECEDEF")
    val textDim = Color.parseColor("#8E939B")
    val accent = Color.parseColor("#E4E6EA")
    val ok = Color.parseColor("#8FB89C")
    val danger = Color.parseColor("#D98880")
    val onAccent = Color.parseColor("#111214")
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
    radius = dpf(16f)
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

        val shape = context.roundedBackground(Palette.accent, 14f)
        background = RippleDrawable(ColorStateList.valueOf(0x33000000), shape, null)

        iconView.setColorFilter(Palette.onAccent)
        labelView.apply {
            setTextColor(Palette.onAccent)
            textSize = 16f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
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
