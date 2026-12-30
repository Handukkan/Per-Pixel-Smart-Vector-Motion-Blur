package com.openvectorblur

import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.RippleDrawable
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.appbar.MaterialToolbar
import com.hikkiv.openvectorblur.R

private const val FILL = ViewGroup.LayoutParams.MATCH_PARENT
private const val HUG = ViewGroup.LayoutParams.WRAP_CONTENT

class CreditsActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        setTheme(R.style.Theme_OpenVectorBlur)
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Palette.bg)
            fitsSystemWindows = true
        }
        val toolbar = MaterialToolbar(this).apply {
            title = "Credits"
            setTitleTextColor(Palette.text)
            setNavigationIcon(androidx.appcompat.R.drawable.abc_ic_ab_back_material)
            setNavigationIconTint(Palette.text)
            setNavigationOnClickListener { finish() }
        }
        root.addView(toolbar, LinearLayout.LayoutParams(FILL, HUG))

        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(8), dp(16), dp(24))
        }
        content.addView(hero())

        content.addView(card("How it works").apply {
            body.addView(row(badge("1"), "Track", "Estimates how each pixel moves"))
            body.addView(row(badge("2"), "Blur", "Smears pixels along that motion"))
            body.addView(row(badge("3"), "Export", "Saves to Movies/OpenVectorBlur"))
        }.view, spaced())

        content.addView(card("Created by").apply {
            body.addView(row(badge("H"), "HikkiV", "Developer of OpenVectorBlur"))
        }.view, spaced())

        content.addView(card("Open source libraries").apply {
            body.addView(library("Material Components", "github.com/material-components/material-components-android"))
            body.addView(library("AndroidX", "developer.android.com/jetpack/androidx"))
            body.addView(library("Kotlin Coroutines", "github.com/Kotlin/kotlinx.coroutines"))
        }.view, spaced())

        root.addView(ScrollView(this).apply { addView(content) }, LinearLayout.LayoutParams(FILL, 0, 1f))
        setContentView(root)
    }

    private fun spaced() = LinearLayout.LayoutParams(FILL, HUG).apply { topMargin = dp(12) }

    /** App icon, name, tagline and version. */
    private fun hero() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER_HORIZONTAL
        setPadding(0, dp(16), 0, dp(16))

        addView(ImageView(context).apply {
            setImageDrawable(packageManager.getApplicationIcon(packageName))
        }, LinearLayout.LayoutParams(dp(96), dp(96)))
        addView(TextView(context).apply {
            text = "OpenVectorBlur"
            type(com.google.android.material.R.style.TextAppearance_Material3_HeadlineSmall, Palette.text)
        }, LinearLayout.LayoutParams(HUG, HUG).apply { topMargin = dp(16) })
        addView(TextView(context).apply {
            text = "Per-pixel vector motion blur for Android"
            gravity = Gravity.CENTER
            body()
        })

        val version = runCatching { packageManager.getPackageInfo(packageName, 0).versionName }.getOrNull()
        if (version != null) {
            addView(TextView(context).apply {
                text = "Version $version"
                type(com.google.android.material.R.style.TextAppearance_Material3_LabelMedium, Palette.text)
                setPadding(dp(12), dp(6), dp(12), dp(6))
                background = roundedBackground(Palette.cardHi, 16f)
            }, LinearLayout.LayoutParams(HUG, HUG).apply { topMargin = dp(12) })
        }
    }

    private class Section(val view: android.view.View, val body: LinearLayout)

    private fun card(title: String): Section {
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(16), 0, dp(8))
        }
        body.addView(TextView(this).apply {
            text = title
            type(com.google.android.material.R.style.TextAppearance_Material3_TitleSmall, Palette.accent)
            setPadding(dp(20), 0, dp(20), dp(4))
        })
        val card = sectionCard()
        card.addView(body, ViewGroup.LayoutParams(FILL, HUG))
        return Section(card, body)
    }

    private fun badge(label: String) = TextView(this).apply {
        text = label
        gravity = Gravity.CENTER
        type(com.google.android.material.R.style.TextAppearance_Material3_TitleMedium, Palette.text)
        background = roundedBackground(Palette.selected, 20f)
    }

    private fun row(leading: TextView, title: String, detail: String) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(20), dp(10), dp(20), dp(10))
        addView(leading, LinearLayout.LayoutParams(dp(40), dp(40)))
        addView(LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            addView(TextView(context).apply {
                text = title
                type(com.google.android.material.R.style.TextAppearance_Material3_TitleMedium, Palette.text)
            })
            addView(TextView(context).apply {
                text = detail
                body()
            })
        }, LinearLayout.LayoutParams(0, HUG, 1f).apply { marginStart = dp(16) })
    }

    /** A tappable row that opens the library's project page. */
    private fun library(name: String, address: String) =
        row(badge(name.take(1)), name, "Apache License 2.0").apply {
            background = RippleDrawable(
                ColorStateList.valueOf(withAlpha(Palette.text, 0x28)), null, ColorDrawable(Color.WHITE)
            )
            isClickable = true
            isFocusable = true
            contentDescription = "Open the $name project page"
            setOnClickListener {
                try {
                    startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://$address")))
                } catch (e: ActivityNotFoundException) {
                    android.widget.Toast.makeText(context, "No browser found", android.widget.Toast.LENGTH_SHORT).show()
                }
            }
        }
}
