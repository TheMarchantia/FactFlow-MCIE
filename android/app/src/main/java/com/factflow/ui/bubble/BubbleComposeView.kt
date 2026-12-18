package com.factflow.ui.bubble

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandHorizontally
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkHorizontally
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.factflow.capture.RecordingManager
import kotlinx.coroutines.delay

// ---------------------------------------------------------------------------
// Palette: neon glass rings (green / red / amber / silver) to match the app UI
// ---------------------------------------------------------------------------

private val Green = Color(0xFF22E6A0)
private val Red = Color(0xFFFF3B4E)
private val Amber = Color(0xFFFFB22E)
private val Silver = Color(0xFFE2E8F0)
private val CaptionBg = Color(0xB3080B12)

/** One knob for the overall size. 1f = the original 64dp bubble. */
private const val SCALE = 0.8f
private val BOX_SIZE: Dp = (64f * SCALE).dp
private val RING_RADIUS: Dp = (27f * SCALE).dp
private val GLYPH_BOX: Dp = (46f * SCALE).dp

/** Time for the processing comet to lap the ring once (lower = faster). */
private const val LAP_MS = 900

/** No touch and no state change for this long -> the bubble fades back. */
private const val AUTO_DIM_AFTER_MS = 8_000L

// ---------------------------------------------------------------------------
// Stage helpers
// ---------------------------------------------------------------------------

/** Short text badge for callers that still want one (e.g. notifications). */
fun formatProcessingBadge(stage: String?, is429: Boolean, is503: Boolean): String {
    if (is503) return "503"
    if (is429) return "429"
    if (stage.isNullOrBlank()) return "..."
    val s = stage.uppercase()
    return when {
        s.contains("503") -> "503"
        s.contains("429") -> "429"
        s.contains("UPLOAD") -> "UPLOADING"
        s.contains("PREPROC") || s.contains("INGEST") || s.contains("DEMUX") -> "INGESTING"
        s.contains("TRANSCR") || s.contains("SPEECH") || s.contains("WHISPER") || s.contains("ASR") -> "TRANSCRIP"
        s.contains("OCR") || s.contains("VISION") || s.contains("PADDLE") -> "OCR"
        s.contains("MCIE") || s.contains("ALIGN") -> "MCIE"
        s.contains("FUSIO") -> "FUSION"
        s.contains("VPG") || s.contains("PAYLOAD") || s.contains("PACKAGE") -> "VPG"
        s.contains("REASON") || s.contains("VERDICT") -> "REASONING"
        s.contains("VERIF") || s.contains("SEARCH") -> "VERIFYING"
        s.contains("FETCH") -> "FETCHING"
        else -> s.take(9)
    }
}

/** Maps a raw backend stage to a pipeline step (0..4), or -1 if unknown. Used for the caption text. */
internal fun processingStepIndex(stage: String?): Int {
    val s = stage?.uppercase() ?: return -1
    return when {
        s.contains("UPLOAD") -> 0
        s.contains("PREPROC") || s.contains("INGEST") || s.contains("DEMUX") ||
                s.contains("TRANSCR") || s.contains("SPEECH") || s.contains("WHISPER") ||
                s.contains("ASR") || s.contains("OCR") || s.contains("VISION") ||
                s.contains("PADDLE") -> 1
        s.contains("MCIE") || s.contains("ALIGN") || s.contains("FUSIO") ||
                s.contains("VPG") || s.contains("PAYLOAD") || s.contains("PACKAGE") -> 2
        s.contains("REASON") || s.contains("VERDICT") -> 3
        s.contains("VERIF") || s.contains("SEARCH") || s.contains("FETCH") -> 4
        else -> -1
    }
}

private fun processingCaption(stage: String?): String = when (processingStepIndex(stage)) {
    0 -> "Uploading"
    1 -> "Reading audio & text"
    2 -> "Combining signals"
    3 -> "Reasoning"
    4 -> "Verifying sources"
    else -> "Working"
}

// ---------------------------------------------------------------------------
// Look per state
// ---------------------------------------------------------------------------

private enum class Glyph { SEARCH, CHECK, CROSS, ALERT, QUESTION }

private data class BubbleLook(
    val accent: Color,
    /** true = tri-color brand rim (green/red/amber), same as the orb on the home screen. */
    val brand: Boolean,
    val glyph: Glyph,
    val caption: String?,
    val description: String,
)

private fun bubbleLook(
    state: RecordingManager.State,
    verdict: String?,
    stage: String?,
    is429: Boolean,
    is503: Boolean,
): BubbleLook = when (state) {
    RecordingManager.State.IDLE ->
        BubbleLook(Silver, true, Glyph.SEARCH, null, "FactFlow. Tap to fact-check")

    RecordingManager.State.RECORDING ->
        BubbleLook(Red, false, Glyph.SEARCH, "Recording", "FactFlow is recording")

    RecordingManager.State.PROCESSING -> {
        val caption = processingCaption(stage)
        BubbleLook(Silver, true, Glyph.SEARCH, caption, "FactFlow: $caption")
    }

    RecordingManager.State.DONE -> when (verdict) {
        "TRUE" -> BubbleLook(Green, false, Glyph.CHECK, "True", "Verdict: true")
        "FALSE" -> BubbleLook(Red, false, Glyph.CROSS, "False", "Verdict: false")
        "MISLEADING" -> BubbleLook(Amber, false, Glyph.ALERT, "Misleading", "Verdict: misleading")
        else -> BubbleLook(Silver, false, Glyph.QUESTION, "Inconclusive", "Verdict: inconclusive")
    }

    RecordingManager.State.ERROR -> when {
        is503 -> BubbleLook(Red, false, Glyph.ALERT, "Server busy (503)", "Error: server busy")
        is429 -> BubbleLook(Amber, false, Glyph.ALERT, "Rate limited (429)", "Error: rate limited")
        else -> BubbleLook(Red, false, Glyph.ALERT, "Something went wrong", "Error")
    }
}

// ---------------------------------------------------------------------------
// Public composable
// ---------------------------------------------------------------------------

/**
 * Neon glass ring overlay bubble, drawn entirely in Compose.
 *
 * - IDLE:       static tri-color neon ring (green / red / amber), same as the app icon.
 * - RECORDING:  red ring with a pulsing glow and a pulsing dot.
 * - PROCESSING: a fast brand-gradient comet laps the ring. It is decorative and deliberately
 *               not tied to the backend stage, so it always looks brisk.
 * - DONE:       ring + glyph in the verdict color (green true, red false, amber misleading, silver inconclusive).
 * - ERROR:      alert glyph, amber for 429, red otherwise.
 *
 * After [AUTO_DIM_AFTER_MS] without a touch or a state change the bubble fades to a lower opacity,
 * and returns to normal on the next touch or state change.
 *
 * [showStageCaption] slides a glass label beside the bubble ("Verifying sources").
 * It widens the composable, so enable it only if the overlay window is wrap-content.
 * With the default (false) the layout stays exactly BOX_SIZE x BOX_SIZE (64dp * SCALE).
 */
/** Global tick incremented whenever BubbleService's OnTouchListener detects a touch on the overlay. */
var bubbleTouchTick by mutableStateOf(0)

fun notifyBubbleTouched() {
    bubbleTouchTick++
}

@Composable
fun BubbleComposeContent(showStageCaption: Boolean = false) {
    val state = RecordingManager.currentState
    val stage = RecordingManager.processingStage
    val verdict = RecordingManager.lastVerdict?.claims?.firstOrNull()?.verdict?.uppercase()

    val is429 = RecordingManager.lastError?.contains("429") == true || stage?.contains("429") == true
    val is503 = RecordingManager.lastError?.contains("503") == true || stage?.contains("503") == true

    val look = bubbleLook(state, verdict, stage, is429, is503)
    val accent by animateColorAsState(look.accent, tween(350), label = "accent")

    // Fade back when the user hasn't touched the bubble (or seen a state change) for a while.
    var dimmed by remember { mutableStateOf(false) }
    LaunchedEffect(state, verdict, bubbleTouchTick) {
        dimmed = false
        delay(AUTO_DIM_AFTER_MS)
        dimmed = true
    }

    val targetAlpha = when (state) {
        RecordingManager.State.IDLE -> if (dimmed) 0.35f else 0.8f
        RecordingManager.State.RECORDING -> if (dimmed) 0.7f else 0.95f // stays easy to see while recording
        RecordingManager.State.PROCESSING -> if (dimmed) 0.55f else 0.95f
        RecordingManager.State.DONE, RecordingManager.State.ERROR -> if (dimmed) 0.5f else 1f
    }
    val bubbleAlpha by animateFloatAsState(
        targetValue = targetAlpha,
        animationSpec = tween(if (dimmed) 1200 else 250),
        label = "bubbleAlpha",
    )

    // Keep the last caption alive while the pill animates out.
    var lastCaption by remember { mutableStateOf(look.caption.orEmpty()) }
    LaunchedEffect(look.caption) { look.caption?.let { lastCaption = it } }

    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(
            modifier = Modifier
                .size(BOX_SIZE)
                .graphicsLayer { alpha = bubbleAlpha }
                .semantics { contentDescription = look.description },
            contentAlignment = Alignment.Center,
        ) {
            GlassFill(accent, look.brand)

            when (state) {
                RecordingManager.State.IDLE ->
                    NeonRim(accent = accent, brand = true, glow = { 0.8f })

                RecordingManager.State.RECORDING -> RecordingLayer(accent)

                RecordingManager.State.PROCESSING -> {
                    ProcessingRing()
                    GlyphCanvas(look.glyph, Color.White.copy(alpha = 0.85f))
                }

                RecordingManager.State.DONE, RecordingManager.State.ERROR -> {
                    NeonRim(accent = accent)
                    GlyphCanvas(look.glyph, accent)
                }
            }
        }

        AnimatedVisibility(
            visible = showStageCaption && look.caption != null,
            enter = fadeIn(tween(200)) + expandHorizontally(tween(200)),
            exit = fadeOut(tween(200)) + shrinkHorizontally(tween(200)),
        ) {
            CaptionPill(text = look.caption ?: lastCaption, accent = accent)
        }
    }
}

// ---------------------------------------------------------------------------
// Pieces
// ---------------------------------------------------------------------------

/** Dark translucent interior with a faint tint toward the rim, like the reference rings. */
@Composable
private fun GlassFill(accent: Color, brand: Boolean) {
    val edgeTint = if (brand) Amber.copy(alpha = 0.08f) else accent.copy(alpha = 0.12f)
    Canvas(Modifier.fillMaxSize()) {
        val r = RING_RADIUS.toPx() - 1.dp.toPx()
        drawCircle(
            brush = Brush.radialGradient(
                colors = listOf(
                    Color.Black.copy(alpha = 0.50f),
                    Color.Black.copy(alpha = 0.34f),
                    edgeTint,
                ),
                center = center,
                radius = r,
            ),
            radius = r,
            center = center,
        )
    }
}

private fun DrawScope.rimBrush(accent: Color, brand: Boolean): Brush =
    if (brand) {
        Brush.sweepGradient(
            0.00f to Amber,
            0.12f to Amber,
            0.30f to Red,
            0.44f to Red,
            0.58f to Green,
            0.80f to Green,
            1.00f to Amber,
            center = center,
        )
    } else {
        SolidColor(accent)
    }

/** Bright thin rim + stacked soft strokes for glow + inner hairline + corner highlights. */
@Composable
private fun NeonRim(accent: Color, brand: Boolean = false, glow: () -> Float = { 1f }) {
    Canvas(Modifier.fillMaxSize()) {
        val r = RING_RADIUS.toPx()
        val brush = rimBrush(accent, brand)
        val g = glow()
        drawCircle(brush, r, center, alpha = 0.07f * g, style = Stroke(7.dp.toPx()))
        drawCircle(brush, r, center, alpha = 0.12f * g, style = Stroke(4.5.dp.toPx()))
        drawCircle(brush, r, center, alpha = 0.22f * g, style = Stroke(3.dp.toPx()))
        drawCircle(brush, r, center, alpha = 1f, style = Stroke(1.8.dp.toPx()))
        drawCircle(brush, r - 3.dp.toPx(), center, alpha = 0.40f, style = Stroke(0.8.dp.toPx()))
        drawSpecular(r)
    }
}

/** The two small white glints on the rim (top-left strong, bottom-right soft). */
private fun DrawScope.drawSpecular(r: Float) {
    val rr = r - 1.5.dp.toPx()
    val topLeft = Offset(center.x - rr, center.y - rr)
    val arcSize = Size(rr * 2f, rr * 2f)
    val cap = Stroke(1.2.dp.toPx(), cap = StrokeCap.Round)
    drawArc(Color.White.copy(alpha = 0.75f), 195f, 60f, false, topLeft, arcSize, style = cap)
    drawArc(Color.White.copy(alpha = 0.45f), 15f, 35f, false, topLeft, arcSize, style = cap)
}

/**
 * Decorative loader, not tied to the backend stage: a bright comet laps a dim brand ring
 * once every [LAP_MS]. The animation only exists while this composable is in the tree.
 */
@Composable
private fun ProcessingRing() {
    val transition = rememberInfiniteTransition(label = "processing")
    val spin by transition.animateFloat(
        initialValue = 0f,
        targetValue = 360f,
        animationSpec = infiniteRepeatable(tween(LAP_MS, easing = LinearEasing)),
        label = "spin",
    )

    Canvas(Modifier.fillMaxSize()) {
        val r = RING_RADIUS.toPx()

        // Dim full ring so the brand colors stay visible behind the comet.
        drawCircle(rimBrush(Silver, brand = true), r, center, alpha = 0.30f, style = Stroke(1.5.dp.toPx()))

        // Tail fades in from nothing, head is the brightest point.
        val comet = Brush.sweepGradient(
            0.00f to Green.copy(alpha = 0f),
            0.40f to Green.copy(alpha = 0f),
            0.62f to Green,
            0.82f to Amber,
            0.95f to Red,
            0.99f to Color.White,
            1.00f to Color.White.copy(alpha = 0f),
            center = center,
        )
        rotate(spin, center) {
            drawCircle(comet, r, center, alpha = 0.10f, style = Stroke(7.dp.toPx()))
            drawCircle(comet, r, center, alpha = 0.20f, style = Stroke(4.5.dp.toPx()))
            drawCircle(comet, r, center, alpha = 1f, style = Stroke(1.8.dp.toPx(), cap = StrokeCap.Round))
        }
        drawSpecular(r)
    }
}

@Composable
private fun RecordingLayer(accent: Color) {
    val transition = rememberInfiniteTransition(label = "recording")
    val pulse by transition.animateFloat(
        initialValue = 1f,
        targetValue = 0.35f,
        animationSpec = infiniteRepeatable(
            animation = tween(700, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "pulse",
    )
    NeonRim(accent = accent, glow = { 0.6f + 0.8f * pulse })
    Canvas(Modifier.size(GLYPH_BOX)) {
        val s = size.minDimension
        drawCircle(accent.copy(alpha = pulse * 0.25f), radius = s * 0.26f, center = center)
        drawCircle(accent.copy(alpha = pulse), radius = s * 0.14f, center = center)
    }
}

@Composable
private fun GlyphCanvas(glyph: Glyph, color: Color) {
    Canvas(Modifier.size(GLYPH_BOX)) {
        drawGlyph(glyph, color.copy(alpha = color.alpha * 0.25f), widthMul = 2.4f) // soft glow
        drawGlyph(glyph, color, widthMul = 1f)
    }
}

@Composable
private fun CaptionPill(text: String, accent: Color) {
    Text(
        text = text,
        color = Color.White,
        fontSize = 11.sp,
        fontWeight = FontWeight.Medium,
        maxLines = 1,
        softWrap = false,
        modifier = Modifier
            .padding(start = 6.dp)
            .clip(RoundedCornerShape(99.dp))
            .background(CaptionBg)
            .border(1.dp, accent.copy(alpha = 0.55f), RoundedCornerShape(99.dp))
            .padding(horizontal = 10.dp, vertical = 5.dp),
    )
}

// ---------------------------------------------------------------------------
// Glyphs (drawn, so they tint and scale cleanly)
// ---------------------------------------------------------------------------

private fun DrawScope.drawGlyph(glyph: Glyph, color: Color, widthMul: Float) {
    val s = size.minDimension * 0.5f
    val c = center
    val w = s * 0.12f * widthMul
    val stroke = Stroke(width = w, cap = StrokeCap.Round, join = StrokeJoin.Round)

    when (glyph) {
        Glyph.SEARCH -> {
            val lens = Offset(c.x - s * 0.06f, c.y - s * 0.06f)
            drawCircle(color = color, radius = s * 0.30f, center = lens, style = stroke)
            drawLine(
                color = color,
                start = Offset(lens.x + s * 0.21f, lens.y + s * 0.21f),
                end = Offset(c.x + s * 0.34f, c.y + s * 0.34f),
                strokeWidth = w,
                cap = StrokeCap.Round,
            )
        }

        Glyph.CHECK -> {
            val p = Path().apply {
                moveTo(c.x - s * 0.30f, c.y + s * 0.02f)
                lineTo(c.x - s * 0.08f, c.y + s * 0.24f)
                lineTo(c.x + s * 0.32f, c.y - s * 0.20f)
            }
            drawPath(path = p, color = color, style = stroke)
        }

        Glyph.CROSS -> {
            val d = s * 0.24f
            drawLine(color, Offset(c.x - d, c.y - d), Offset(c.x + d, c.y + d), w, StrokeCap.Round)
            drawLine(color, Offset(c.x - d, c.y + d), Offset(c.x + d, c.y - d), w, StrokeCap.Round)
        }

        Glyph.ALERT -> {
            drawLine(
                color = color,
                start = Offset(c.x, c.y - s * 0.30f),
                end = Offset(c.x, c.y + s * 0.06f),
                strokeWidth = w,
                cap = StrokeCap.Round,
            )
            drawCircle(color = color, radius = w * 0.75f, center = Offset(c.x, c.y + s * 0.28f))
        }

        Glyph.QUESTION -> {
            val r = s * 0.22f
            val arcCenter = Offset(c.x, c.y - s * 0.14f)
            drawArc(
                color = color,
                startAngle = 180f,
                sweepAngle = 220f,
                useCenter = false,
                topLeft = Offset(arcCenter.x - r, arcCenter.y - r),
                size = Size(r * 2f, r * 2f),
                style = stroke,
            )
            drawLine(
                color = color,
                start = Offset(c.x + r * 0.77f, arcCenter.y + r * 0.64f),
                end = Offset(c.x, c.y + s * 0.08f),
                strokeWidth = w,
                cap = StrokeCap.Round,
            )
            drawCircle(color = color, radius = w * 0.75f, center = Offset(c.x, c.y + s * 0.30f))
        }
    }
}
