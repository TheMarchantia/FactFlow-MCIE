package com.factflow.ui.bubble

import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.LayerDrawable
import android.os.Build
import android.text.TextUtils
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.view.animation.AccelerateInterpolator
import android.view.animation.OvershootInterpolator
import android.widget.LinearLayout
import android.widget.TextView
import com.factflow.network.ClaimVerdict
import com.factflow.network.VerdictResponse
import com.factflow.util.FactCheckShareHelper
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * A compact, rectangular floating verification card that expands smoothly from
 * the floating bubble, features a visual confidence bar, and can be dragged
 * anywhere across the screen.
 */
class VerdictPopup(private val context: Context) {

    private val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private var popupView: View? = null

    /** Custom layout that intercepts drag gestures anywhere on the card while preserving button taps. */
    private class DraggableCardLayout(
        context: Context,
        private val windowManager: WindowManager,
        private val params: WindowManager.LayoutParams
    ) : LinearLayout(context) {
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
                    if (hypot(dx.toDouble(), dy.toDouble()) > touchSlop) {
                        return true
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

    fun show(
        bubbleX: Int,
        bubbleY: Int,
        verdict: VerdictResponse,
        onClose: () -> Unit,
        onViewFullDetails: () -> Unit
    ) {
        if (popupView != null) return

        val displayMetrics = context.resources.displayMetrics
        val screenWidth = displayMetrics.widthPixels
        val screenHeight = displayMetrics.heightPixels
        val cardWidth = dp(328)
        val margin = dp(14)
        val bubbleSize = dp(56)

        val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE
        }

        val params = WindowManager.LayoutParams(
            cardWidth,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
        }

        // Anchor card relative to bubble location
        val isBubbleOnRight = bubbleX > (screenWidth / 2)
        if (isBubbleOnRight) {
            params.x = (bubbleX - cardWidth + bubbleSize).coerceIn(margin, screenWidth - cardWidth - margin)
        } else {
            params.x = bubbleX.coerceIn(margin, screenWidth - cardWidth - margin)
        }
        params.y = (bubbleY - dp(10)).coerceIn(dp(40), screenHeight - dp(240))

        val claim = verdict.claims.firstOrNull()
        val accent = VerdictTheme.accent(claim?.verdict)

        val root = DraggableCardLayout(context, windowManager, params).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(12), dp(18), dp(16))
            // Dark glass tinted with the verdict color, plus a glowing verdict-colored edge.
            background = VerdictTheme.cardBackground(
                accent = accent,
                radiusPx = dp(24).toFloat(),
                density = context.resources.displayMetrics.density,
            )
            elevation = dp(18).toFloat()
        }

        // Drag handle pill at top
        val dragHandle = View(context).apply {
            layoutParams = LinearLayout.LayoutParams(dp(36), dp(4)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                bottomMargin = dp(10)
            }
            background = roundedBackground(intArrayOf(Color.argb(120, 255, 255, 255)), 8f)
        }
        root.addView(dragHandle)

        // Header: "VERIFICATION READY" + Verdict Badge
        val header = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val title = label("VERIFICATION READY", 10.5f, true, Color.argb(190, 230, 236, 249)).apply {
            letterSpacing = 0.12f
        }
        header.addView(title, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        header.addView(verdictBadge(claim))
        root.addView(header)

        // Claim text (1-2 lines with ellipsis)
        val rawClaim = claim?.claimText ?: ""
        val claimText = if (rawClaim.isBlank() || rawClaim.contains("No explicit claim detected", ignoreCase = true) || rawClaim.contains("No claim", ignoreCase = true)) {
            val sum = claim?.summary ?: ""
            val claimMatch = Regex("""[Tt]he claim that (.+?) is (factually |true|false|misleading|incorrect|unsubstantiated|accurate|verified|untrue|bogus)""", RegexOption.IGNORE_CASE).find(sum)
            claimMatch?.groupValues?.get(1)?.trim()?.replaceFirstChar { it.uppercase() }
                ?: sum.takeIf { it.isNotBlank() }?.split(".")?.firstOrNull()?.trim()
                ?: "Verified Claim"
        } else {
            rawClaim
        }
        val claimView = label(claimText, 14.5f, true, Color.WHITE).apply {
            maxLines = 2
            ellipsize = TextUtils.TruncateAt.END
            setPadding(0, dp(8), 0, dp(3))
        }
        root.addView(claimView)

        // Short Summary (concise 2-3 lines)
        val summaryText = claim?.shortSummary?.takeIf { it.isNotBlank() }
            ?: claim?.summary?.takeIf { it.isNotBlank() }
            ?: "No explanation is available."
        val summaryView = label(summaryText, 12.5f, false, Color.argb(220, 233, 239, 250)).apply {
            maxLines = 3
            ellipsize = TextUtils.TruncateAt.END
            setLineSpacing(dp(2).toFloat(), 1f)
            setPadding(0, 0, 0, dp(3))
        }
        root.addView(summaryView)

        // Visual Confidence Bar (shifted up closer to summary)
        val confidence = claim?.confidence ?: 0
        val meterParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            topMargin = dp(2)
            bottomMargin = dp(14)
        }
        root.addView(confidenceMeter(confidence), meterParams)

        // Action Buttons: "Share ↗", "Show more", & "Dismiss"
        val actions = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val shareBtn = TextView(context).apply {
            text = "Share ↗"
            textSize = 12.5f
            isSingleLine = true
            maxLines = 1
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            gravity = Gravity.CENTER
            setTextColor(Color.rgb(129, 185, 248))
            setPadding(dp(8), 0, dp(8), 0)
            background = roundedBackground(
                intArrayOf(Color.argb(45, 66, 133, 244)),
                14f,
                Color.argb(90, 100, 181, 246)
            )
            setOnClickListener {
                val shareMessage = FactCheckShareHelper.formatShareMessage(
                    claimText = claimText,
                    verdict = claim?.verdict ?: "INCONCLUSIVE",
                    confidence = claim?.confidence,
                    summary = summaryText,
                    sources = claim?.sources ?: emptyList()
                )
                FactCheckShareHelper.shareFactCheck(context, shareMessage, claimText)
            }
        }
        val showMore = TextView(context).apply {
            text = "Show more"
            textSize = 12.5f
            isSingleLine = true
            maxLines = 1
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            gravity = Gravity.CENTER
            setTextColor(Color.argb(255, 20, 31, 52))
            setPadding(dp(8), 0, dp(8), 0)
            background = roundedBackground(intArrayOf(Color.argb(255, 230, 236, 255)), 14f)
            setOnClickListener {
                dismiss()
                onViewFullDetails()
            }
        }
        val dismissBtn = TextView(context).apply {
            text = "Dismiss"
            textSize = 12.5f
            isSingleLine = true
            maxLines = 1
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            setPadding(dp(8), 0, dp(8), 0)
            background = roundedBackground(intArrayOf(Color.argb(55, 255, 255, 255)), 14f)
            setOnClickListener {
                dismiss()
                onClose()
            }
        }
        val buttonHeight = dp(38)
        actions.addView(
            shareBtn,
            LinearLayout.LayoutParams(0, buttonHeight, 1f).apply { marginEnd = dp(6) }
        )
        actions.addView(
            showMore,
            LinearLayout.LayoutParams(0, buttonHeight, 1.25f).apply { marginEnd = dp(6) }
        )
        actions.addView(
            dismissBtn,
            LinearLayout.LayoutParams(0, buttonHeight, 0.95f)
        )
        root.addView(actions)

        // Expansion animation originating from bubble side
        root.pivotX = if (isBubbleOnRight) cardWidth.toFloat() else 0f
        root.pivotY = 0f
        root.scaleX = 0.05f
        root.scaleY = 0.05f
        root.alpha = 0f

        windowManager.addView(root, params)
        popupView = root

        root.animate()
            .scaleX(1f)
            .scaleY(1f)
            .alpha(1f)
            .setDuration(260)
            .setInterpolator(OvershootInterpolator(1.15f))
            .start()
    }

    fun dismiss() {
        val view = popupView ?: return
        popupView = null
        view.animate()
            .scaleX(0.05f)
            .scaleY(0.05f)
            .alpha(0f)
            .setDuration(180)
            .setInterpolator(AccelerateInterpolator())
            .withEndAction {
                runCatching { windowManager.removeView(view) }
            }
            .start()
    }

    fun isShowing(): Boolean = popupView != null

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
            background = roundedBackground(intArrayOf(Color.argb(45, 255, 255, 255)), 6f)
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
        val label = label("Confidence $clamped%", 11.5f, true, Color.argb(230, 255, 255, 255))
        container.addView(label, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            marginEnd = dp(10)
        })
        container.addView(track, LinearLayout.LayoutParams(0, dp(8), 1f))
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

/**
 * Verdict -> color mapping shared by VerdictPopup and FullReportPopup.
 * Same palette as the bubble ring: green = true, red = false, amber = misleading,
 * silver = inconclusive / unknown.
 */
internal object VerdictTheme {

    fun accent(verdict: String?): Int = when (verdict?.uppercase()) {
        "TRUE" -> Color.rgb(34, 230, 160)      // #22E6A0
        "FALSE" -> Color.rgb(255, 59, 78)      // #FF3B4E
        "MISLEADING" -> Color.rgb(255, 178, 46) // #FFB22E
        else -> Color.rgb(226, 232, 240)       // #E2E8F0 silver
    }

    /** Dark text for badges that sit on a bright accent fill (white is too faint on neon colors). */
    val onAccent: Int = Color.rgb(10, 14, 22)

    /** How much verdict color leaks into the card fill. 0 = none. */
    private const val FILL_TINT = 0.04f

    /** Edge strokes, widest to thinnest: (width in dp, alpha 0..255). Lower alpha = fainter. */
    private val EDGE_LAYERS = listOf(
        6f to 8,    // wide, barely-there halo
        3f to 18,   // soft glow
        1f to 140,  // thin edge line
    )

    private fun withAlpha(color: Int, alpha: Int): Int =
        Color.argb(alpha, Color.red(color), Color.green(color), Color.blue(color))

    /** Blends [tint] into [base] by [amount] (0..1), keeping base's alpha. */
    private fun mix(base: Int, tint: Int, amount: Float): Int {
        val a = amount.coerceIn(0f, 1f)
        return Color.argb(
            Color.alpha(base),
            (Color.red(base) * (1f - a) + Color.red(tint) * a).roundToInt(),
            (Color.green(base) * (1f - a) + Color.green(tint) * a).roundToInt(),
            (Color.blue(base) * (1f - a) + Color.blue(tint) * a).roundToInt(),
        )
    }

    /**
     * Frosted dark card with a verdict-colored edge only. The edge is a thin line plus two wider,
     * fainter strokes layered inside it, which reads as a very soft inner glow. Tune it with
     * [FILL_TINT] and [EDGE_LAYERS] (views can't draw a real blur or an outer shadow here,
     * because the overlay window is exactly the card's size).
     */
    fun cardBackground(accent: Int, radiusPx: Float, density: Float): Drawable {
        val fill = GradientDrawable(
            GradientDrawable.Orientation.TL_BR,
            intArrayOf(
                mix(Color.argb(204, 12, 19, 34), accent, FILL_TINT),
                mix(Color.argb(198, 18, 27, 46), accent, FILL_TINT),
            ),
        ).apply { cornerRadius = radiusPx }

        val layers = mutableListOf<Drawable>(fill)
        val insets = mutableListOf(0)

        EDGE_LAYERS.forEach { (widthDp, alpha) ->
            val w = (widthDp * density).roundToInt().coerceAtLeast(1)
            val half = w / 2
            layers += GradientDrawable().apply {
                setColor(Color.TRANSPARENT)
                // Inset by half the stroke so the whole stroke sits inside the card outline.
                cornerRadius = (radiusPx - half).coerceAtLeast(0f)
                setStroke(w, withAlpha(accent, alpha))
            }
            insets += half
        }

        return LayerDrawable(layers.toTypedArray()).also { layerDrawable ->
            insets.forEachIndexed { index, inset ->
                layerDrawable.setLayerInset(index, inset, inset, inset, inset)
            }
        }
    }
}