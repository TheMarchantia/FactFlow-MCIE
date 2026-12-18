package com.factflow

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import com.factflow.network.StatsResponse
import com.factflow.ui.upcoming.WhatsUpcomingScreen
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.List
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.factflow.FactFlowApp
import com.factflow.capture.BubbleService
import com.factflow.capture.CaptureService
import com.factflow.capture.RecordingManager
import com.factflow.network.HistoryItem
import com.factflow.ui.components.AtmosphericGlowBackground
import com.factflow.ui.components.ChevronRightIcon
import com.factflow.ui.components.FactFlowCircleIconButton
import com.factflow.ui.components.FactFlowColors
import com.factflow.ui.components.FactFlowFlatCard
import com.factflow.ui.components.FactFlowVerdictChip
import com.factflow.ui.components.GlassBox
import com.factflow.ui.components.TuneIcon
import com.factflow.ui.history.HistoryScreen
import com.factflow.ui.history.formatDisplayDate
import com.factflow.ui.settings.SettingsScreen

class MainActivity : ComponentActivity() {
    override fun onResume() {
        super.onResume()
        BubbleService.isRunning = isServiceRunning(BubbleService::class.java)
    }

    private fun isServiceRunning(serviceClass: Class<*>): Boolean {
        val manager = getSystemService(ACTIVITY_SERVICE) as? android.app.ActivityManager
        @Suppress("DEPRECATION")
        for (service in manager?.getRunningServices(Integer.MAX_VALUE) ?: emptyList()) {
            if (serviceClass.name == service.service.className) {
                return true
            }
        }
        return false
    }


    private val requestNotificationLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { }

    private val requestAudioPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            requestScreenCaptureConsent()
        } else {
            Toast.makeText(this, "Microphone access is needed to verify a clip's audio.", Toast.LENGTH_LONG).show()
        }
    }

    private val requestScreenCaptureLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        val data = result.data
        if (result.resultCode == RESULT_OK && data != null) {
            val intent = Intent(this, BubbleService::class.java)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) startForegroundService(intent) else startService(intent)
            CaptureService.initSession(this, result.resultCode, data)
        } else {
            Toast.makeText(this, "Screen recording permission is required to verify a clip.", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestNotificationsIfNeeded()

        setContent {
            var currentScreen by remember { mutableStateOf("main") }

            BackHandler(enabled = currentScreen != "main") {
                currentScreen = "main"
            }

            FactFlowTheme {
                when (currentScreen) {
                    "main" -> {
                        MainScreen(
                            onStartBubble = ::startBubbleOrRequestPermissions,
                            onStopBubble = {
                                BubbleService.isRunning = false
                                stopService(Intent(this, BubbleService::class.java))
                            },
                            onViewHistory = { currentScreen = "history" },
                            onOpenSettings = { currentScreen = "settings" },
                            onOpenWhatsUpcoming = { currentScreen = "upcoming" },
                        )
                    }
                    "history" -> {
                        HistoryScreen(onBack = { currentScreen = "main" })
                    }
                    "settings" -> {
                        SettingsScreen(onBack = { currentScreen = "main" })
                    }
                    "upcoming" -> {
                        WhatsUpcomingScreen(onBack = { currentScreen = "main" })
                    }
                }
            }
        }
    }

    private fun requestNotificationsIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && ContextCompat.checkSelfPermission(
                this, Manifest.permission.POST_NOTIFICATIONS,
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            requestNotificationLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
    }

    private fun startBubbleOrRequestPermissions() {
        if (!Settings.canDrawOverlays(this)) {
            startActivity(Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName"),
            ))
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestAudioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
            return
        }
        requestScreenCaptureConsent()
    }

    private fun requestScreenCaptureConsent() {
        val projectionManager = getSystemService(MediaProjectionManager::class.java)
        requestScreenCaptureLauncher.launch(projectionManager.createScreenCaptureIntent())
    }
}

@Composable
private fun FactFlowTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = FactFlowColors.ButtonPrimaryBg,
            onPrimary = FactFlowColors.ButtonPrimaryText,
            secondary = FactFlowColors.TextSecondary,
            background = FactFlowColors.BackgroundBase,
            surface = Color(0xFF121D33),
            onSurface = FactFlowColors.TextPrimary,
        ),
        content = content,
    )
}

@Composable
fun MainScreen(
    onStartBubble: () -> Unit,
    onStopBubble: () -> Unit,
    onViewHistory: () -> Unit,
    onOpenSettings: () -> Unit,
    onOpenWhatsUpcoming: () -> Unit,
) {
    val isBubbleRunning = BubbleService.isRunning

    val infiniteTransition = rememberInfiniteTransition(label = "bubbleAlive")

    // Increased breathing pulse depth (1.0f -> 1.09f) without vertical levitation
    val bubbleScale by infiniteTransition.animateFloat(
        initialValue = 1.0f,
        targetValue = 1.09f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1600, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse
        ),
        label = "bubbleScale"
    )

    val auraAlpha by infiniteTransition.animateFloat(
        initialValue = 0.20f,
        targetValue = 0.65f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1600, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse
        ),
        label = "bubbleAuraAlpha"
    )

    val auraScale by infiniteTransition.animateFloat(
        initialValue = 1.0f,
        targetValue = 1.25f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1600, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse
        ),
        label = "bubbleAuraScale"
    )

    val liveVerdict = RecordingManager.lastVerdict
    val liveClaim = liveVerdict?.claims?.firstOrNull()

    var backendLatestItem by remember { mutableStateOf<HistoryItem?>(null) }
    var isLoadingLatest by remember { mutableStateOf(false) }
    var statsData by remember { mutableStateOf<StatsResponse?>(null) }

    // Query the actual latest verification and activity stats from backend database
    LaunchedEffect(Unit) {
        isLoadingLatest = true
        try {
            val response = FactFlowApp.api.getHistory(limit = 1)
            backendLatestItem = response.results.firstOrNull()
        } catch (e: Exception) {
            android.util.Log.e("MainScreen", "Failed to query backend latest history", e)
        } finally {
            isLoadingLatest = false
        }
        try {
            statsData = FactFlowApp.api.getStats()
        } catch (e: Exception) {
            android.util.Log.e("MainScreen", "Failed to query backend stats", e)
        }
    }

    // Determine the real display values: live current session takes priority, then actual database record
    val hasResult = liveClaim != null || backendLatestItem != null
    val displayClaimText = liveClaim?.claimText
        ?: backendLatestItem?.claimText
        ?: "No verifications recorded yet"

    val displayVerdict = liveClaim?.verdict
        ?: backendLatestItem?.verdict
        ?: "INCONCLUSIVE"

    val displayConfidence = liveClaim?.confidence
        ?: backendLatestItem?.confidence
        ?: 0

    val displayHeaderLabel = when {
        liveClaim != null -> "Latest result · Just now"
        backendLatestItem != null -> "Last result · ${formatDisplayDate(backendLatestItem!!.generatedAt)}"
        else -> "Verification status"
    }

    AtmosphericGlowBackground {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .padding(start = 20.dp, end = 20.dp, top = 8.dp, bottom = 12.dp),
        ) {
            // 1. Header with Brand Title & Settings Tune Icon Button
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 6.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "FactFlow",
                        fontSize = 32.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = (-0.02).sp,
                        color = FactFlowColors.TextPrimary,
                    )
                    Spacer(Modifier.height(3.dp))
                    Text(
                        text = "Verify what you watch, without leaving it.",
                        fontSize = 14.sp,
                        lineHeight = 19.sp,
                        color = FactFlowColors.TextSecondary,
                    )
                }
                Spacer(Modifier.width(14.dp))
                FactFlowCircleIconButton(
                    onClick = onOpenSettings,
                    size = 44.dp,
                ) {
                    TuneIcon(tint = FactFlowColors.TextPrimary)
                }
            }

            Spacer(Modifier.height(18.dp))

            // 2. Central Cards Cluster (Hero Card + Last Result Card + Your Activity Card)
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                // Main Hero Glass Card
                GlassBox(
                    modifier = Modifier.fillMaxWidth(),
                    cornerRadius = 24.dp,
                ) {
                    Column(
                        modifier = Modifier.padding(20.dp),
                        horizontalAlignment = Alignment.Start,
                    ) {
                        // Header Row: OVERLAY + Ready chip
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "OVERLAY",
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                letterSpacing = 1.2.sp,
                                color = FactFlowColors.TextTertiary,
                            )
                            Row(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(99.dp))
                                    .background(FactFlowColors.VerdictTrue.copy(alpha = 0.18f))
                                    .padding(horizontal = 11.dp, vertical = 5.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Default.Check,
                                    contentDescription = null,
                                    tint = FactFlowColors.VerdictTrue,
                                    modifier = Modifier.size(13.dp)
                                )
                                Text(
                                    text = if (isBubbleRunning) "Active" else "Ready",
                                    color = FactFlowColors.VerdictTrue,
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.SemiBold
                                )
                            }
                        }

                        Spacer(Modifier.height(16.dp))

                        // Center emblem & copy
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(14.dp),
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            // Living Specular Glass Bubble
                            Box(
                                modifier = Modifier.size(64.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                if (isBubbleRunning) {
                                    // Living ambient aura glow radiating behind the sphere
                                    Box(
                                        modifier = Modifier
                                            .size(64.dp)
                                            .graphicsLayer {
                                                scaleX = auraScale
                                                scaleY = auraScale
                                            }
                                            .clip(CircleShape)
                                            .background(
                                                Brush.radialGradient(
                                                    colors = listOf(
                                                        Color(0xFF34D399).copy(alpha = auraAlpha * 0.55f),
                                                        Color(0xFFFBBF24).copy(alpha = auraAlpha * 0.35f),
                                                        Color.Transparent,
                                                    )
                                                )
                                            )
                                    )
                                }

                                Image(
                                    painter = painterResource(id = R.drawable.hero_bubble),
                                    contentDescription = "FactFlow Bubble",
                                    modifier = Modifier
                                        .size(64.dp)
                                        .graphicsLayer {
                                            if (isBubbleRunning) {
                                                scaleX = bubbleScale
                                                scaleY = bubbleScale
                                            }
                                        }
                                        .clip(CircleShape)
                                )
                            }

                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "Ready to verify",
                                    fontFamily = FontFamily.Serif,
                                    fontSize = 22.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = FactFlowColors.TextPrimary,
                                    lineHeight = 28.sp,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                Spacer(Modifier.height(3.dp))
                                Text(
                                    text = "Tap the bubble to start, tap again to finish.",
                                    fontSize = 13.sp,
                                    lineHeight = 18.sp,
                                    color = FactFlowColors.TextSecondary,
                                )
                            }
                        }

                        Spacer(Modifier.height(18.dp))

                        // Solid Primary Pill Button: Enable bubble (Height 52dp)
                        Button(
                            onClick = {
                                if (isBubbleRunning) onStopBubble() else onStartBubble()
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(52.dp),
                            shape = RoundedCornerShape(99.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = FactFlowColors.ButtonPrimaryBg,
                                contentColor = FactFlowColors.ButtonPrimaryText,
                            ),
                            contentPadding = PaddingValues(0.dp),
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.Center
                            ) {
                                Icon(
                                    imageVector = if (isBubbleRunning) Icons.Default.Close else Icons.Default.PlayArrow,
                                    contentDescription = null,
                                    tint = FactFlowColors.ButtonPrimaryText,
                                    modifier = Modifier.size(18.dp),
                                )
                                Spacer(Modifier.width(8.dp))
                                Text(
                                    text = if (isBubbleRunning) "Disable bubble" else "Enable bubble",
                                    fontSize = 15.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = FactFlowColors.ButtonPrimaryText,
                                )
                            }
                        }
                    }
                }

                // Last Result Flat Card (Actually connected to backend database)
                FactFlowFlatCard(
                    modifier = Modifier.fillMaxWidth(),
                    cornerRadius = 24.dp,
                    onClick = onViewHistory,
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 20.dp, vertical = 18.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = displayHeaderLabel,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Medium,
                                color = FactFlowColors.TextTertiary,
                            )
                            ChevronRightIcon()
                        }

                        Spacer(Modifier.height(6.dp))

                        Text(
                            text = displayClaimText,
                            fontFamily = FontFamily.Serif,
                            fontSize = 17.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = FactFlowColors.TextPrimary,
                            lineHeight = 23.sp,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )

                        Spacer(Modifier.height(10.dp))

                        if (hasResult) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                FactFlowVerdictChip(
                                    verdict = displayVerdict,
                                    isSmall = false,
                                )
                                Text(
                                    text = "$displayConfidence% confidence",
                                    fontSize = 13.sp,
                                    color = FactFlowColors.TextTertiary,
                                )
                            }
                        } else {
                            Text(
                                text = "Tap the bubble to start verifying clips",
                                fontSize = 12.5.sp,
                                color = FactFlowColors.TextSecondary,
                            )
                        }
                    }
                }

                // Your Activity Flat Card (Matches Image 2)
                FactFlowFlatCard(
                    modifier = Modifier.fillMaxWidth(),
                    cornerRadius = 24.dp,
                    onClick = onViewHistory,
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 20.dp, vertical = 18.dp),
                    ) {
                        // Header: 3-bar activity icon + YOUR ACTIVITY + Chevron
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                ActivityBarIcon(
                                    modifier = Modifier.size(15.dp),
                                    tint = FactFlowColors.TextTertiary,
                                )
                                Text(
                                    text = "YOUR ACTIVITY",
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    letterSpacing = 1.2.sp,
                                    color = FactFlowColors.TextTertiary,
                                )
                            }
                            ChevronRightIcon()
                        }

                        Spacer(Modifier.height(10.dp))

                        // Hero Stat: Big number + clips processed
                        Row(
                            verticalAlignment = Alignment.Bottom,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Text(
                                text = "${statsData?.totalClips ?: 0}",
                                fontSize = 36.sp,
                                fontWeight = FontWeight.Bold,
                                letterSpacing = (-0.02).sp,
                                color = FactFlowColors.TextPrimary,
                                lineHeight = 36.sp,
                            )
                            Text(
                                text = "clips processed",
                                fontSize = 14.sp,
                                color = FactFlowColors.TextSecondary,
                                modifier = Modifier.padding(bottom = 4.dp),
                            )
                        }

                        Spacer(Modifier.height(14.dp))

                        // Segmented proportional horizontal bar
                        SegmentedActivityBar(
                            trueCount = statsData?.verdicts?.get("TRUE") ?: 0,
                            misleadingCount = statsData?.verdicts?.get("MISLEADING") ?: 0,
                            falseCount = statsData?.verdicts?.get("FALSE") ?: 0,
                            totalCount = statsData?.totalClips ?: 0,
                        )

                        Spacer(Modifier.height(14.dp))

                        // 3 Stat Tiles in a row
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            StatTile(
                                label = "True",
                                count = statsData?.verdicts?.get("TRUE") ?: 0,
                                color = Color(0xFF34D399),
                                bgColor = Color(0xFF132A26).copy(alpha = 0.75f),
                                borderColor = Color(0xFF34D399).copy(alpha = 0.22f),
                                modifier = Modifier.weight(1f),
                            )
                            StatTile(
                                label = "Misleading",
                                count = statsData?.verdicts?.get("MISLEADING") ?: 0,
                                color = Color(0xFFFBBF24),
                                bgColor = Color(0xFF2A2413).copy(alpha = 0.75f),
                                borderColor = Color(0xFFFBBF24).copy(alpha = 0.22f),
                                modifier = Modifier.weight(1f),
                            )
                            StatTile(
                                label = "False",
                                count = statsData?.verdicts?.get("FALSE") ?: 0,
                                color = Color(0xFFF87171),
                                bgColor = Color(0xFF2A1619).copy(alpha = 0.75f),
                                borderColor = Color(0xFFF87171).copy(alpha = 0.22f),
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(12.dp))

            // 3. Bottom Actions: History & Hide Bubble (Height 52dp)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                // History Button (Frosted Translucent Pill)
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(52.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(Color.White.copy(alpha = 0.08f))
                        .border(1.dp, Color.White.copy(alpha = 0.16f), RoundedCornerShape(16.dp))
                        .clickable(onClick = onViewHistory),
                    contentAlignment = Alignment.Center,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.Center,
                    ) {
                        Icon(
                            imageVector = Icons.Default.List,
                            contentDescription = null,
                            tint = FactFlowColors.TextPrimary,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = "History",
                            color = FactFlowColors.TextPrimary,
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                }

                // What's upcoming Button (Delicate Outline Pill with Sparkle Icon)
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(52.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(Color.White.copy(alpha = 0.04f))
                        .border(1.dp, Color.White.copy(alpha = 0.14f), RoundedCornerShape(16.dp))
                        .clickable(onClick = onOpenWhatsUpcoming),
                    contentAlignment = Alignment.Center,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.Center,
                    ) {
                        SparkleIcon(
                            tint = FactFlowColors.TextSecondary,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = "What's upcoming",
                            color = FactFlowColors.TextSecondary,
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                }
            }
        }
    }
}


@Composable
fun ActivityBarIcon(modifier: Modifier = Modifier, tint: Color = FactFlowColors.TextTertiary) {
    Canvas(modifier = modifier.size(15.dp)) {
        val w = size.width
        val h = size.height
        val barWidth = w * 0.22f
        val spacing = (w - (barWidth * 3)) / 2f
        val cornerRadius = CornerRadius(1.5.dp.toPx(), 1.5.dp.toPx())

        val h1 = h * 0.60f
        drawRoundRect(
            color = tint,
            topLeft = Offset(0f, h - h1),
            size = Size(barWidth, h1),
            cornerRadius = cornerRadius,
        )
        val h2 = h * 1.0f
        drawRoundRect(
            color = tint,
            topLeft = Offset(barWidth + spacing, h - h2),
            size = Size(barWidth, h2),
            cornerRadius = cornerRadius,
        )
        val h3 = h * 0.75f
        drawRoundRect(
            color = tint,
            topLeft = Offset((barWidth + spacing) * 2, h - h3),
            size = Size(barWidth, h3),
            cornerRadius = cornerRadius,
        )
    }
}

@Composable
fun SegmentedActivityBar(
    trueCount: Int,
    misleadingCount: Int,
    falseCount: Int,
    totalCount: Int,
    modifier: Modifier = Modifier,
) {
    Canvas(
        modifier = modifier
            .fillMaxWidth()
            .height(8.dp)
    ) {
        val total = maxOf(totalCount, trueCount + misleadingCount + falseCount, 1)
        val w = size.width
        val h = size.height
        val corner = CornerRadius(h / 2f, h / 2f)
        val gap = 2.5.dp.toPx()

        val trueW = if (trueCount > 0) (trueCount.toFloat() / total) * w else 0f
        val misW = if (misleadingCount > 0) (misleadingCount.toFloat() / total) * w else 0f
        val falseW = if (falseCount > 0) (falseCount.toFloat() / total) * w else 0f
        val remainderCount = maxOf(0, total - (trueCount + misleadingCount + falseCount))
        val remainderW = if (remainderCount > 0) (remainderCount.toFloat() / total) * w else 0f

        val segments = listOf(
            Pair(trueW, Color(0xFF34D399)),
            Pair(misW, Color(0xFFFBBF24)),
            Pair(falseW, Color(0xFFF87171)),
            Pair(remainderW, Color(0xFF374151)),
        ).filter { it.first > 0f }

        if (segments.isEmpty()) {
            drawRoundRect(
                color = Color(0xFF374151),
                size = Size(w, h),
                cornerRadius = corner,
            )
        } else {
            val totalGaps = (segments.size - 1) * gap
            val usableWidth = (w - totalGaps).coerceAtLeast(0f)
            val sumWeights = segments.sumOf { it.first.toDouble() }.toFloat().coerceAtLeast(1f)

            var curX = 0f
            segments.forEachIndexed { index, seg ->
                val segWidth = (seg.first / sumWeights) * usableWidth
                if (segWidth > 0f) {
                    drawRoundRect(
                        color = seg.second,
                        topLeft = Offset(curX, 0f),
                        size = Size(segWidth, h),
                        cornerRadius = corner,
                    )
                    curX += segWidth + gap
                }
            }
        }
    }
}

@Composable
fun StatTile(
    label: String,
    count: Int,
    color: Color,
    bgColor: Color,
    borderColor: Color,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(14.dp))
            .background(bgColor)
            .border(1.dp, borderColor, RoundedCornerShape(14.dp))
            .padding(horizontal = 8.dp, vertical = 10.dp)
    ) {
        Column {
            Text(
                text = label,
                fontSize = 11.5.sp,
                maxLines = 1,
                softWrap = false,
                overflow = TextOverflow.Ellipsis,
                color = FactFlowColors.TextSecondary,
                fontWeight = FontWeight.Medium,
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = "$count",
                fontSize = 20.sp,
                fontWeight = FontWeight.Bold,
                color = color,
            )
        }
    }
}

@Composable
fun SparkleIcon(modifier: Modifier = Modifier, tint: Color = FactFlowColors.TextSecondary) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val cx = w / 2f
        val cy = h / 2f
        val path = Path().apply {
            moveTo(cx, 0f)
            quadraticBezierTo(cx, cy, w, cy)
            quadraticBezierTo(cx, cy, cx, h)
            quadraticBezierTo(cx, cy, 0f, cy)
            quadraticBezierTo(cx, cy, cx, 0f)
            close()
        }
        drawPath(path = path, color = tint)
    }
}
