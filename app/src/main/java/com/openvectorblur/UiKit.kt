package com.openvectorblur

import android.animation.ValueAnimator
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.view.View
import android.view.animation.LinearInterpolator
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.annotation.DrawableRes
import androidx.core.graphics.ColorUtils
import com.google.android.material.card.MaterialCardView
import kotlin.math.roundToInt

/**
 * UI-only helpers for MainActivity: palette, dp helpers, a gradient call-to-action button and the
 * animated "motion trail" banner background. Nothing in here touches the processing pipeline.
 */
internal object Palette {
    val bg = Color.parseColor("#0A0C10")
    val well = Color.parseColor("#06080B")
    val card = Color.parseColor("#12151C")
    val cardHi = Color.parseColor("#1A1E28")
    val stroke = Color.parseColor("#262B38")
    val text = Color.parseColor("#EEF1F7")
    val textDim = Color.parseColor("#9AA3B5")
    val violet = Color.parseColor("#8B6CFF")
    val cyan = Color.parseColor("#22D3EE")
    val pink = Color.parseColor("#FF5C93")
    val ok = Color.parseColor("#3DDC97")
    val danger = Color.parseColor("#FF6B6B")
    val onAccent = Color.parseColor("#0A0C10")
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
    radius = dpf(22f)
    setCardBackgroundColor(Palette.card)
    strokeColor = Palette.stroke
    strokeWidth = dp(1)
    cardElevation = 0f
    maxCardElevation = 0f
}

/** Violet -> cyan call-to-action button with an icon, a ripple and a dimmed disabled state. */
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

        val shape = GradientDrawable(
            GradientDrawable.Orientation.LEFT_RIGHT,
            intArrayOf(Palette.violet, Palette.cyan)
        ).apply { cornerRadius = context.dpf(18f) }
        background = RippleDrawable(ColorStateList.valueOf(0x33000000), shape, null)

        iconView.setColorFilter(Palette.onAccent)
        labelView.apply {
            setTextColor(Palette.onAccent)
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            letterSpacing = 0.02f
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

/**
 * Slow-moving horizontal streaks that fade out behind their heads, like motion-blur trails.
 * Every streak makes a whole number of passes per cycle, so the loop is seamless.
 */
internal class MotionTrailView(context: Context) : View(context) {

    private class Streak(
        val y: Float,
        val lenDp: Float,
        val thickDp: Float,
        val speed: Int,
        val phase: Float,
        val color: Int,
        val alpha: Int
    )

    private val streaks = listOf(
        Streak(0.18f, 150f, 3f, 2, 0.05f, Palette.cyan, 200),
        Streak(0.34f, 90f, 2f, 3, 0.55f, Palette.violet, 170),
        Streak(0.50f, 190f, 4f, 1, 0.30f, Palette.violet, 220),
        Streak(0.66f, 120f, 2f, 2, 0.80f, Palette.pink, 150),
        Streak(0.82f, 160f, 3f, 1, 0.62f, Palette.cyan, 180),
        Streak(0.26f, 70f, 2f, 3, 0.20f, Palette.pink, 120),
        Streak(0.74f, 100f, 2f, 3, 0.95f, Palette.violet, 130)
    )

    // One unit-length gradient per streak, scaled and moved with a local matrix while drawing.
    private val shaders = streaks.map {
        LinearGradient(
            0f, 0f, 1f, 0f,
            intArrayOf(withAlpha(it.color, 0), withAlpha(it.color, it.alpha)),
            null,
            Shader.TileMode.CLAMP
        )
    }
    private val unitMatrix = Matrix()
    private val rect = RectF()
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var cycle = 0f

    private val animator = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 7000L
        repeatCount = ValueAnimator.INFINITE
        interpolator = LinearInterpolator()
        addUpdateListener {
            cycle = it.animatedValue as Float
            invalidate()
        }
    }

    fun start() {
        if (!animator.isStarted) animator.start()
    }

    fun stop() {
        animator.cancel()
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        for (i in streaks.indices) {
            val s = streaks[i]
            val len = context.dpf(s.lenDp)
            val thick = context.dpf(s.thickDp)
            val travel = w + len
            val x = ((cycle * s.speed + s.phase) % 1f) * travel - len
            val cy = h * s.y
            unitMatrix.setScale(len, 1f)
            unitMatrix.postTranslate(x, 0f)
            shaders[i].setLocalMatrix(unitMatrix)
            paint.shader = shaders[i]
            rect.set(x, cy - thick / 2f, x + len, cy + thick / 2f)
            canvas.drawRoundRect(rect, thick / 2f, thick / 2f, paint)
        }
    }

    override fun onDetachedFromWindow() {
        animator.cancel()
        super.onDetachedFromWindow()
    }
}
