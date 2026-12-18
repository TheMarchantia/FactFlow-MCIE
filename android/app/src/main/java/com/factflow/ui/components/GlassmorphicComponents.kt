package com.factflow.ui.components

import android.os.Build
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * FactFlow Design System Color Tokens (matching files (1) & Apple premium specs).
 */
object FactFlowColors {
    val BackgroundBase = Color(0xFF070B16)
    val TextPrimary = Color(0xFFF2F5FA)
    val TextSecondary = Color(0xFFB4BFD0)
    val TextTertiary = Color(0xFF8A97AB)

    // Verdict Accents
    val VerdictTrue = Color(0xFF6CC49A)
    val VerdictFalse = Color(0xFFE5675F)
    val VerdictMisleading = Color(0xFFE8944A)
    val VerdictInconclusive = Color(0xFF9AA9C0)

    // Button Tokens
    val ButtonPrimaryBg = Color(0xFFE9EEFF)
    val ButtonPrimaryText = Color(0xFF0B1226)

    // Atmospheric Orbs (Vibrant & Atmospheric)
    val OrbGreenCore = Color(0x8030C870)
    val OrbGreenBloom = Color(0x3530C870)

    val OrbAmberCore = Color(0x75F6BA35)
    val OrbAmberBloom = Color(0x30F6BA35)

    val OrbBurgundyCore = Color(0x80DE3B54)
    val OrbBurgundyBloom = Color(0x38DE3B54)

    fun forVerdict(verdict: String?): Color {
        return when (verdict?.uppercase()) {
            "TRUE" -> VerdictTrue
            "FALSE" -> VerdictFalse
            "MISLEADING" -> VerdictMisleading
            "INCONCLUSIVE" -> VerdictInconclusive
            else -> VerdictInconclusive
        }
    }
}

/**
 * Atmospheric multi-color glowing background:
 * Lush Emerald Green (upper-left), Warm Golden Amber (middle-right), and Deep Burgundy/Rose (lower-left)
 * smoothly layered over deep navy.
 */
@Composable
fun AtmosphericGlowBackground(
    modifier: Modifier = Modifier,
    content: @Composable BoxScope.() -> Unit
) {
    Box(
        modifier = modifier
            .fillMaxSize()
            .background(FactFlowColors.BackgroundBase)
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val width = size.width
            val height = size.height

            // 1. Upper-Left Emerald Green Bloom (Lush aura behind title & upper card)
            val orb1Center = Offset(-width * 0.10f, height * 0.12f)
            val orb1Radius = width * 0.72f
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(
                        FactFlowColors.OrbGreenCore,
                        FactFlowColors.OrbGreenBloom,
                        Color.Transparent
                    ),
                    center = orb1Center,
                    radius = orb1Radius
                ),
                radius = orb1Radius,
                center = orb1Center
            )

            // 2. Middle-Right Warm Golden Amber Bloom (Radiates warmth across right edge)
            val orb2Center = Offset(width * 1.10f, height * 0.44f)
            val orb2Radius = width * 0.70f
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(
                        FactFlowColors.OrbAmberCore,
                        FactFlowColors.OrbAmberBloom,
                        Color.Transparent
                    ),
                    center = orb2Center,
                    radius = orb2Radius
                ),
                radius = orb2Radius,
                center = orb2Center
            )

            // 3. Lower-Left Deep Burgundy/Rose Bloom (Rich bottom aura behind bottom card & actions)
            val orb3Center = Offset(-width * 0.10f, height * 0.90f)
            val orb3Radius = width * 0.75f
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(
                        FactFlowColors.OrbBurgundyCore,
                        FactFlowColors.OrbBurgundyBloom,
                        Color.Transparent
                    ),
                    center = orb3Center,
                    radius = orb3Radius
                ),
                radius = orb3Radius,
                center = orb3Center
            )
        }

        content()
    }
}

/**
 * Premium floating frosted glass card:
 * Layered translucent gradient, deep tint, and crisp delicate hairline border (18% white).
 */
@Composable
fun GlassBox(
    modifier: Modifier = Modifier,
    cornerRadius: Dp = 28.dp,
    blurRadius: Dp = 20.dp,
    content: @Composable BoxScope.() -> Unit
) {
    val shape = RoundedCornerShape(cornerRadius)

    Box(
        modifier = modifier
            .clip(shape)
            .background(Color(0x660A1020)) // Subtle deep navy glass body
            .background(
                brush = Brush.verticalGradient(
                    colors = listOf(
                        Color.White.copy(alpha = 0.13f),
                        Color.White.copy(alpha = 0.04f)
                    )
                )
            )
            .border(
                width = 1.dp,
                brush = Brush.verticalGradient(
                    colors = listOf(
                        Color.White.copy(alpha = 0.22f),
                        Color.White.copy(alpha = 0.12f)
                    )
                ),
                shape = shape
            )
    ) {
        content()
    }
}

/**
 * Secondary flat frosted card (.flat in CSS):
 * Translucent glass fill + delicate hairline border.
 */
@Composable
fun FactFlowFlatCard(
    modifier: Modifier = Modifier,
    cornerRadius: Dp = 22.dp,
    onClick: (() -> Unit)? = null,
    content: @Composable BoxScope.() -> Unit
) {
    val shape = RoundedCornerShape(cornerRadius)
    val baseModifier = modifier
        .clip(shape)
        .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier)
        .background(Color(0x550A1020))
        .background(Color.White.copy(alpha = 0.06f))
        .border(width = 1.dp, color = Color.White.copy(alpha = 0.12f), shape = shape)

    Box(modifier = baseModifier) {
        content()
    }
}

/**
 * Circular frosted icon button: prominent 48x48dp circle with delicate border.
 */
@Composable
fun FactFlowCircleIconButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    size: Dp = 48.dp,
    content: @Composable () -> Unit
) {
    Box(
        modifier = modifier
            .size(size)
            .clip(CircleShape)
            .background(Color.White.copy(alpha = 0.08f))
            .border(width = 1.dp, color = Color.White.copy(alpha = 0.16f), shape = CircleShape)
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        content()
    }
}

/**
 * Verdict pill chip: True, False, Misleading, Inconclusive.
 */
@Composable
fun FactFlowVerdictChip(
    verdict: String,
    modifier: Modifier = Modifier,
    isSmall: Boolean = false
) {
    val vColor = FactFlowColors.forVerdict(verdict)
    val vText = when (verdict.uppercase()) {
        "TRUE" -> "True"
        "FALSE" -> "False"
        "MISLEADING" -> "Misleading"
        "INCONCLUSIVE" -> "Inconclusive"
        else -> verdict
    }

    Row(
        modifier = modifier
            .clip(RoundedCornerShape(99.dp))
            .background(vColor.copy(alpha = 0.18f))
            .padding(
                horizontal = if (isSmall) 9.dp else 11.dp,
                vertical = if (isSmall) 3.5.dp else 5.dp
            ),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        when (verdict.uppercase()) {
            "TRUE" -> Icon(
                imageVector = Icons.Default.Check,
                contentDescription = null,
                tint = vColor,
                modifier = Modifier.size(if (isSmall) 12.dp else 14.dp)
            )
            "FALSE" -> Icon(
                imageVector = Icons.Default.Close,
                contentDescription = null,
                tint = vColor,
                modifier = Modifier.size(if (isSmall) 12.dp else 14.dp)
            )
            "MISLEADING" -> Icon(
                imageVector = Icons.Default.Warning,
                contentDescription = null,
                tint = vColor,
                modifier = Modifier.size(if (isSmall) 12.dp else 14.dp)
            )
            else -> Text(
                "?",
                color = vColor,
                fontSize = if (isSmall) 12.sp else 13.sp,
                fontWeight = FontWeight.Bold
            )
        }
        Text(
            text = vText,
            color = vColor,
            fontSize = if (isSmall) 12.sp else 13.sp,
            fontWeight = FontWeight.SemiBold
        )
    }
}

/**
 * Horizontal confidence progress bar: 3.5dp tall with verdict tint.
 */
@Composable
fun ConfidenceProgressBar(
    progress: Float,
    verdict: String,
    modifier: Modifier = Modifier
) {
    val barColor = FactFlowColors.forVerdict(verdict)
    val clampedProgress = progress.coerceIn(0f, 1f)

    Box(
        modifier = modifier
            .height(3.5.dp)
            .clip(RoundedCornerShape(2.dp))
            .background(Color.White.copy(alpha = 0.10f))
    ) {
        Box(
            modifier = Modifier
                .fillMaxHeight()
                .fillMaxWidth(clampedProgress)
                .background(barColor)
        )
    }
}

/**
 * Sliders / Tune icon matching Apple-grade refined stroke.
 */
@Composable
fun TuneIcon(
    modifier: Modifier = Modifier,
    tint: Color = Color.White
) {
    Canvas(modifier = modifier.size(22.dp)) {
        val w = size.width
        val h = size.height
        val strokeWidth = 2.dp.toPx()
        val circleStroke = Stroke(width = strokeWidth)

        // Top line: M4 8h9 M17 8h3
        drawLine(
            color = tint,
            start = Offset(w * (4f / 24f), h * (8f / 24f)),
            end = Offset(w * (13f / 24f), h * (8f / 24f)),
            strokeWidth = strokeWidth,
            cap = StrokeCap.Round
        )
        drawLine(
            color = tint,
            start = Offset(w * (17f / 24f), h * (8f / 24f)),
            end = Offset(w * (20f / 24f), h * (8f / 24f)),
            strokeWidth = strokeWidth,
            cap = StrokeCap.Round
        )
        // Top circle: cx=15, cy=8, r=2
        drawCircle(
            color = tint,
            radius = 2.2.dp.toPx(),
            center = Offset(w * (15f / 24f), h * (8f / 24f)),
            style = circleStroke
        )

        // Bottom line: M4 16h3 M11 16h9
        drawLine(
            color = tint,
            start = Offset(w * (4f / 24f), h * (16f / 24f)),
            end = Offset(w * (7f / 24f), h * (16f / 24f)),
            strokeWidth = strokeWidth,
            cap = StrokeCap.Round
        )
        drawLine(
            color = tint,
            start = Offset(w * (11f / 24f), h * (16f / 24f)),
            end = Offset(w * (20f / 24f), h * (16f / 24f)),
            strokeWidth = strokeWidth,
            cap = StrokeCap.Round
        )
        // Bottom circle: cx=9, cy=16, r=2
        drawCircle(
            color = tint,
            radius = 2.2.dp.toPx(),
            center = Offset(w * (9f / 24f), h * (16f / 24f)),
            style = circleStroke
        )
    }
}

/**
 * Chevron right icon matching M9 5l7 7-7 7.
 */
@Composable
fun ChevronRightIcon(
    modifier: Modifier = Modifier,
    tint: Color = FactFlowColors.TextTertiary
) {
    Canvas(modifier = modifier.size(18.dp)) {
        val w = size.width
        val h = size.height
        val strokeWidth = 2.dp.toPx()

        drawLine(
            color = tint,
            start = Offset(w * (9f / 24f), h * (5f / 24f)),
            end = Offset(w * (16f / 24f), h * (12f / 24f)),
            strokeWidth = strokeWidth,
            cap = StrokeCap.Round
        )
        drawLine(
            color = tint,
            start = Offset(w * (16f / 24f), h * (12f / 24f)),
            end = Offset(w * (9f / 24f), h * (19f / 24f)),
            strokeWidth = strokeWidth,
            cap = StrokeCap.Round
        )
    }
}
