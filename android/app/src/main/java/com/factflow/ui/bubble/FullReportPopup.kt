package com.factflow.ui.bubble

import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.WindowManager
import android.view.animation.OvershootInterpolator
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.factflow.network.ClaimVerdict
import com.factflow.network.Source
import com.factflow.network.VerdictResponse
import com.factflow.util.FactCheckShareHelper
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * The "Full Verification Report" screen described in Section 4.7 -- reached
 * from VerdictPopup's "Show more" button. Renders an overlay above the host app,
 * matching the same frosted liquid-glass transparency as the compact card and
 * allowing smooth dragging anywhere across the screen.
 */
class FullReportPopup(private val context: Context) {

    private val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private var popupView: View? = null

    /** Custom layout that intercepts drag gestures anywhere on the card while preserving button taps and internal scrolling. */
    private class DraggableCardLayout(
        context: Context,
        private val windowManager: WindowManager,
        private val params: WindowManager.LayoutParams
    ) : LinearLayout(context) {
        var scrollView: ScrollView? = null
        private var startX = 0
        private var startY = 0
        private var touchDownX = 0f
        private var touchDownY = 0f
        private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop

        override fun onInterceptTouchEvent(ev: MotionEvent): Boolean {
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    startX = params.x
                    startY = params.y
                    touchDownX = ev.rawX
                    touchDownY = ev.rawY
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = ev.rawX - touchDownX
                    val dy = ev.rawY - touchDownY
                    val dist = hypot(dx.toDouble(), dy.toDouble())
                    if (dist > touchSlop) {
                        val scroll = scrollView
                        if (scroll == null) return true

                        // Check if content actually overflows and needs vertical scrolling
                        val canScrollVertically = scroll.canScrollVertically(1) || scroll.canScrollVertically(-1)
                        if (!canScrollVertically) {
                            // Fits on screen without scrolling: ANY drag moves the card!
                            return true
                        }
                        // Dominant horizontal drag moves the card
                        if (abs(dx) > abs(dy) * 1.2f) {
                            return true
                        }
                        // Drag starting outside the ScrollView (header, handle, close button, margins) moves the card
                        val location = IntArray(2)
                        scroll.getLocationOnScreen(location)
                        val inScrollX = ev.rawX >= location[0] && ev.rawX <= (location[0] + scroll.width)
                        val inScrollY = ev.rawY >= location[1] && ev.rawY <= (location[1] + scroll.height)
                        if (!inScrollX || !inScrollY) {
                            return true
                        }
                    }
                }
            }
            return super.onInterceptTouchEvent(ev)
        }

        override fun onTouchEvent(event: MotionEvent): Boolean {
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> return true
                MotionEvent.ACTION_MOVE -> {
                    val dx = event.rawX - touchDownX
                    val dy = event.rawY - touchDownY
                    params.x = (startX + dx).roundToInt()
                    params.y = (startY + dy).roundToInt()
                    runCatching { windowManager.updateViewLayout(this, params) }
                    return true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> return true
            }
            return super.onTouchEvent(event)
        }
    }

    fun show(verdict: VerdictResponse, onShowLess: () -> Unit, onClose: () -> Unit) {
        if (popupView != null) return

        val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE
        }
        val metrics = DisplayMetrics().also {
            @Suppress("DEPRECATION") windowManager.defaultDisplay.getRealMetrics(it)
        }
        val width = minOf(dp(360), (metrics.widthPixels * 0.92f).roundToInt())
        val height = minOf(dp(580), (metrics.heightPixels * 0.78f).roundToInt())

        val params = WindowManager.LayoutParams(
            width, height, overlayType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            android.graphics.PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = (metrics.widthPixels - width) / 2
            y = (metrics.heightPixels - height) / 2
        }

        val claim = verdict.claims.firstOrNull()
        val accent = VerdictTheme.accent(claim?.verdict)
        val root = DraggableCardLayout(context, windowManager, params).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(14), dp(20), dp(18))
            // Same verdict-colored glass + glowing edge as the compact card (see VerdictTheme).
            background = VerdictTheme.cardBackground(
                accent = accent,
                radiusPx = dp(26).toFloat(),
                density = context.resources.displayMetrics.density,
            )
            elevation = dp(18).toFloat()
        }

        val dragHandle = View(context).apply {
            layoutParams = LinearLayout.LayoutParams(dp(40), dp(4)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                bottomMargin = dp(12)
            }
            background = roundedBackground(intArrayOf(Color.argb(120, 255, 255, 255)), 8f)
        }
        root.addView(dragHandle)

        val header = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val title = label("VERIFICATION REPORT", 12f, true, Color.argb(200, 230, 236, 249)).apply {
            letterSpacing = 0.14f
        }
        header.addView(title, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        header.addView(verdictBadge(claim))
        root.addView(header)

        val scroll = ScrollView(context).apply {
            isFillViewport = true
            overScrollMode = View.OVER_SCROLL_IF_CONTENT_SCROLLS
            // The default scrollbar is drawn on top of the text. Hide it and hint at more
            // content with a soft fade at the top/bottom edge instead.
            isVerticalScrollBarEnabled = false
            isVerticalFadingEdgeEnabled = true
            setFadingEdgeLength(dp(20))
        }
        root.scrollView = scroll

        val content = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(16), 0, 0)
        }

        content.addView(sectionLabel("CLAIM"))
        val rawClaim = claim?.claimText ?: ""
        val fullClaimText = if (rawClaim.isBlank() || rawClaim.contains("No explicit claim detected", ignoreCase = true) || rawClaim.contains("No claim", ignoreCase = true)) {
            val sum = claim?.summary ?: ""
            val claimMatch = Regex("""[Tt]he claim that (.+?) is (factually |true|false|misleading|incorrect|unsubstantiated|accurate|verified|untrue|bogus)""", RegexOption.IGNORE_CASE).find(sum)
            claimMatch?.groupValues?.get(1)?.trim()?.replaceFirstChar { it.uppercase() }
                ?: sum.takeIf { it.isNotBlank() }?.split(".")?.firstOrNull()?.trim()
                ?: "Verified Claim"
        } else {
            rawClaim
        }
        content.addView(
            label(fullClaimText, 17f, true, Color.WHITE).apply {
                setLineSpacing(dp(2).toFloat(), 1f)
                setPadding(0, dp(5), 0, dp(16))
            },
        )

        content.addView(sectionLabel("CONFIDENCE"))
        content.addView(confidenceMeter(claim?.confidence ?: 0).apply {
            (layoutParams as? LinearLayout.LayoutParams)?.topMargin = dp(6)
        })
        content.addView(View(context).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(16))
        })

        content.addView(sectionLabel("DETAILED EXPLANATION"))
        val explanationText = claim?.detailedSummary ?: claim?.summary ?: "No explanation is available."
        content.addView(
            label(explanationText, 14.5f, false, Color.argb(224, 233, 239, 250)).apply {
                setLineSpacing(dp(4).toFloat(), 1f)
                setPadding(0, dp(5), 0, dp(16))
            },
        )

        val sources = claim?.sources.orEmpty()
        content.addView(sectionLabel(if (sources.isEmpty()) "SOURCES" else "SOURCES (${sources.size})"))
        if (sources.isEmpty()) {
            content.addView(
                label("No sources were returned for this verdict.", 13.5f, false, Color.argb(190, 210, 218, 235)).apply {
                    setPadding(0, dp(5), 0, 0)
                },
            )
        } else {
            sources.forEach { source ->
                content.addView(sourceRow(source).apply {
                    (layoutParams as? LinearLayout.LayoutParams)?.topMargin = dp(8)
                })
            }
        }

        scroll.addView(content)
        root.addView(scroll, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))

        val actions = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val shareReportBtn = TextView(context).apply {
            text = "Share Report ↗"
            textSize = 12f
            isSingleLine = true
            maxLines = 1
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            gravity = Gravity.CENTER
            setTextColor(Color.rgb(129, 185, 248))
            setPadding(dp(6), 0, dp(6), 0)
            background = roundedBackground(
                intArrayOf(Color.argb(50, 66, 133, 244)),
                14f,
                Color.argb(100, 100, 181, 246)
            )
            setOnClickListener {
                val shareMessage = FactCheckShareHelper.formatShareMessage(
                    claimText = fullClaimText,
                    verdict = claim?.verdict ?: "INCONCLUSIVE",
                    confidence = claim?.confidence,
                    summary = explanationText,
                    sources = claim?.sources ?: emptyList()
                )
                FactCheckShareHelper.shareFactCheck(context, shareMessage, fullClaimText)
            }
        }
        val showLessBtn = TextView(context).apply {
            text = "Show less"
            textSize = 12.5f
            isSingleLine = true
            maxLines = 1
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            gravity = Gravity.CENTER
            setTextColor(Color.argb(255, 20, 31, 52))
            setPadding(dp(6), 0, dp(6), 0)
            background = roundedBackground(intArrayOf(Color.argb(255, 230, 236, 255)), 14f)
            setOnClickListener {
                dismiss()
                onShowLess()
            }
        }
        val closeBtn = TextView(context).apply {
            text = "Close"
            textSize = 12.5f
            isSingleLine = true
            maxLines = 1
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            setPadding(dp(6), 0, dp(6), 0)
            background = roundedBackground(intArrayOf(Color.argb(55, 255, 255, 255)), 14f)
            setOnClickListener {
                dismiss()
                onClose()
            }
        }
        val btnHeight = dp(42)
        actions.addView(
            shareReportBtn,
            LinearLayout.LayoutParams(0, btnHeight, 1.25f).apply { marginEnd = dp(6) }
        )
        actions.addView(
            showLessBtn,
            LinearLayout.LayoutParams(0, btnHeight, 1.05f).apply { marginEnd = dp(6) }
        )
        actions.addView(
            closeBtn,
            LinearLayout.LayoutParams(0, btnHeight, 0.90f)
        )
        root.addView(actions, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = dp(14)
        })

        root.scaleX = 0.92f
        root.scaleY = 0.92f
        root.alpha = 0f

        windowManager.addView(root, params)
        popupView = root

        root.animate()
            .scaleX(1f)
            .scaleY(1f)
            .alpha(1f)
            .setDuration(220)
            .setInterpolator(OvershootInterpolator(1.08f))
            .start()
    }

    fun dismiss() {
        val view = popupView ?: return
        popupView = null
        view.animate()
            .scaleX(0.92f)
            .scaleY(0.92f)
            .alpha(0f)
            .setDuration(160)
            .withEndAction {
                runCatching { windowManager.removeView(view) }
            }
            .start()
    }

    fun isShowing(): Boolean = popupView != null

    private fun sourceRow(source: Source): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(14), dp(10), dp(14), dp(10))
        background = roundedBackground(intArrayOf(Color.argb(35, 255, 255, 255)), 14f)
        addView(label(source.name, 13.5f, true, Color.WHITE))
        addView(
            label(hostOf(source.url), 11.5f, false, Color.argb(190, 199, 218, 255)).apply {
                setPadding(0, dp(2), 0, 0)
            },
        )
        setOnClickListener {
            runCatching {
                val intent = Intent(Intent.ACTION_VIEW, Uri.parse(source.url)).apply {
                    flags = Intent.FLAG_ACTIVITY_NEW_TASK
                }
                context.startActivity(intent)
            }
        }
    }

    private fun hostOf(url: String): String = runCatching { Uri.parse(url).host }.getOrNull() ?: url

    private fun confidenceMeter(confidence: Int): LinearLayout {
        val clamped = confidence.coerceIn(0, 100)
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val fillColor = when {
            clamped >= 75 -> Color.rgb(77, 198, 147)
            clamped >= 45 -> Color.rgb(237, 178, 82)
            else -> Color.rgb(242, 99, 112)
        }
        val track = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            background = roundedBackground(intArrayOf(Color.argb(40, 255, 255, 255)), 6f)
        }
        val filledSegment = View(context).apply {
            if (clamped > 0) background = roundedBackground(intArrayOf(fillColor), 6f)
        }
        val emptySegment = View(context)
        val filledWeight = clamped.coerceAtLeast(1).toFloat()
        val emptyWeight = (100 - clamped).coerceAtLeast(1).toFloat()
        track.addView(filledSegment, LinearLayout.LayoutParams(0, dp(8), filledWeight))
        if (clamped < 100) {
            track.addView(emptySegment, LinearLayout.LayoutParams(0, dp(8), emptyWeight))
        }
        container.addView(track, LinearLayout.LayoutParams(0, dp(8), 1f).apply { marginEnd = dp(12) })
        container.addView(label("$clamped%", 13.5f, true, Color.WHITE))
        return container
    }

    private fun verdictBadge(claim: ClaimVerdict?): TextView {
        val verdict = claim?.verdict?.uppercase() ?: "UNKNOWN"
        val color = VerdictTheme.accent(verdict)
        return label(verdict, 11f, true, VerdictTheme.onAccent).apply {
            background = roundedBackground(intArrayOf(color), 14f)
            setPadding(dp(10), dp(5), dp(10), dp(5))
        }
    }

    private fun sectionLabel(text: String): TextView = label(text, 10f, true, Color.argb(165, 204, 216, 238)).apply {
        letterSpacing = 0.12f
    }

    private fun label(text: String, sizeSp: Float, bold: Boolean, color: Int): TextView = TextView(context).apply {
        this.text = text
        textSize = sizeSp
        setTextColor(color)
        typeface = Typeface.create("sans-serif", if (bold) Typeface.BOLD else Typeface.NORMAL)
    }

    private fun roundedBackground(colors: IntArray, radius: Float, stroke: Int? = null): GradientDrawable {
        val drawable = if (colors.size == 1) {
            GradientDrawable().apply { setColor(colors[0]) }
        } else {
            GradientDrawable(GradientDrawable.Orientation.TL_BR, colors)
        }
        return drawable.apply {
            cornerRadius = dp(radius.roundToInt()).toFloat()
            stroke?.let { setStroke(dp(1), it) }
        }
    }

    private fun dp(value: Int): Int = (value * context.resources.displayMetrics.density).roundToInt()
}