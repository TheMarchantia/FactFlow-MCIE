package com.factflow.ui.upcoming

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.factflow.ui.components.AtmosphericGlowBackground
import com.factflow.ui.components.FactFlowColors
import com.factflow.ui.components.FactFlowFlatCard

data class UpcomingFeature(
    val status: String,
    val statusColor: Color,
    val statusBg: Color,
    val title: String,
    val description: String,
    val targetVersion: String,
)

val defaultUpcomingFeatures = listOf(
    UpcomingFeature(
        status = "NEXT RELEASE",
        statusColor = Color(0xFF34D399),
        statusBg = Color(0x2234D399),
        title = "Automated Context Replay",
        description = "Timeline-synchronized side-by-side video playback highlighting recognized claims and on-screen text overlays.",
        targetVersion = "v1.2 · Vision & UI Sync",
    ),
    UpcomingFeature(
        status = "IN DEVELOPMENT",
        statusColor = Color(0xFFFBBF24),
        statusBg = Color(0x22FBBF24),
        title = "Multi-Speaker Voice Fingerprinting",
        description = "Acoustic diarization isolating foreground creator claims from background noise and secondary speech tracks.",
        targetVersion = "v1.3 · Speech ASR Engine",
    ),
    UpcomingFeature(
        status = "PLANNED",
        statusColor = Color(0xFF60A5FA),
        statusBg = Color(0x2260A5FA),
        title = "Cross-Platform Deepfake Radar",
        description = "Deep neural artifact inspection detecting synthetic face swaps, lip-sync latency, and AI audio cloning markers.",
        targetVersion = "v1.4 · Neural Verification",
    ),
    UpcomingFeature(
        status = "COMMUNITY REQUEST",
        statusColor = Color(0xFFC084FC),
        statusBg = Color(0x22C084FC),
        title = "Consensus Fact-Check Registry",
        description = "Decentralized factual cross-referencing letting accredited sources attach corroborating evidence directly to verified claims.",
        targetVersion = "v2.0 · Grounding Platform",
    ),
)

@Composable
fun WhatsUpcomingScreen(
    onBack: () -> Unit,
    features: List<UpcomingFeature> = defaultUpcomingFeatures,
) {
    AtmosphericGlowBackground {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 8.dp),
        ) {
            // Header: Back button + Title
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 8.dp, bottom = 16.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .size(44.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.08f))
                        .border(1.dp, Color.White.copy(alpha = 0.16f), CircleShape)
                        .clickable(onClick = onBack),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                        contentDescription = "Back",
                        tint = FactFlowColors.TextPrimary,
                        modifier = Modifier.size(20.dp),
                    )
                }

                Spacer(modifier = Modifier.width(14.dp))

                Column {
                    Text(
                        text = "What's Upcoming",
                        fontFamily = FontFamily.Serif,
                        fontSize = 24.sp,
                        fontWeight = FontWeight.Bold,
                        color = FactFlowColors.TextPrimary,
                        letterSpacing = (-0.02).sp,
                    )
                    Spacer(modifier = Modifier.height(2.dp))
                    Text(
                        text = "Modules & capabilities in active development",
                        fontSize = 13.sp,
                        color = FactFlowColors.TextSecondary,
                    )
                }
            }

            // Scrollable list of feature cards
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                features.forEach { item ->
                    UpcomingFeatureCard(item)
                }

                Spacer(modifier = Modifier.height(16.dp))
            }
        }
    }
}

@Composable
private fun UpcomingFeatureCard(item: UpcomingFeature) {
    FactFlowFlatCard(
        modifier = Modifier.fillMaxWidth(),
        cornerRadius = 24.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp, vertical = 18.dp),
        ) {
            // Status Tag
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(item.statusBg)
                        .border(1.dp, item.statusColor.copy(alpha = 0.35f), RoundedCornerShape(8.dp))
                        .padding(horizontal = 9.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = item.status,
                        fontSize = 10.5.sp,
                        fontWeight = FontWeight.Bold,
                        color = item.statusColor,
                        letterSpacing = 0.08.sp,
                    )
                }

                Text(
                    text = item.targetVersion,
                    fontSize = 11.5.sp,
                    color = FactFlowColors.TextTertiary,
                )
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Title
            Text(
                text = item.title,
                fontFamily = FontFamily.Serif,
                fontSize = 18.sp,
                fontWeight = FontWeight.SemiBold,
                color = FactFlowColors.TextPrimary,
                lineHeight = 23.sp,
            )

            Spacer(modifier = Modifier.height(8.dp))

            // Description
            Text(
                text = item.description,
                fontSize = 13.5.sp,
                color = FactFlowColors.TextSecondary,
                lineHeight = 19.sp,
            )
        }
    }
}
