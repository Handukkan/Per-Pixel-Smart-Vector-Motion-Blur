package com.openvectorblur

import android.graphics.Color
import android.os.Bundle
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.color.MaterialColors
import kotlin.math.roundToInt

class CreditsActivity : AppCompatActivity() {

    private fun Int.dp(): Int = (this * resources.displayMetrics.density).roundToInt()

    override fun onCreate(savedInstanceState: Bundle?) {
        setTheme(com.google.android.material.R.style.Theme_Material3_Dark_NoActionBar)
        super.onCreate(savedInstanceState)

        val surface = MaterialColors.getColor(
            this, com.google.android.material.R.attr.colorSurface, Color.parseColor("#121212")
        )
        val onSurface = MaterialColors.getColor(
            this, com.google.android.material.R.attr.colorOnSurface, Color.WHITE
        )
        val onSurfaceVariant = MaterialColors.getColor(
            this, com.google.android.material.R.attr.colorOnSurfaceVariant, Color.LTGRAY
        )

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(surface)
            fitsSystemWindows = true
        }

        val toolbar = MaterialToolbar(this).apply {
            title = "Credits"
            setTitleTextColor(onSurface)
            setBackgroundColor(surface)
            setNavigationIcon(androidx.appcompat.R.drawable.abc_ic_ab_back_material)
            setNavigationIconTint(onSurface)
            setNavigationOnClickListener { finish() }
        }
        root.addView(toolbar, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ))

        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(16.dp(), 16.dp(), 16.dp(), 24.dp())
        }

        fun heading(text: String) = TextView(this).apply {
            this.text = text
            textSize = 18f
            setTextColor(onSurface)
            setPadding(0, 16.dp(), 0, 4.dp())
        }
        fun body(text: String) = TextView(this).apply {
            this.text = text
            textSize = 14f
            setTextColor(onSurfaceVariant)
        }

        content.addView(heading("OpenVectorBlur"))
        content.addView(body("Per-pixel smart vector motion blur for Android."))

        content.addView(heading("Created by"))
        content.addView(body("Handukkan"))

        content.addView(heading("Libraries"))
        content.addView(body("• Material Components for Android\n• AndroidX\n• Kotlin Coroutines"))

        // add more sections here

        root.addView(ScrollView(this).apply { addView(content) },
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))

        setContentView(root)
    }
}
