package com.factflow.ui.history

import android.content.Intent
import android.net.Uri
import android.widget.Toast
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.factflow.FactFlowApp
import com.factflow.network.HistoryItem
import com.factflow.network.Source
import com.factflow.ui.components.AtmosphericGlowBackground
import com.factflow.ui.components.ConfidenceProgressBar
import com.factflow.ui.components.FactFlowCircleIconButton
import com.factflow.ui.components.FactFlowColors
import com.factflow.ui.components.FactFlowFlatCard
import com.factflow.ui.components.FactFlowVerdictChip
import com.factflow.util.FactCheckShareHelper
import kotlinx.coroutines.launch

fun formatDisplayDate(raw: String): String {
    return try {
        val parts = raw.take(10).split("-")
        if (parts.size == 3) {
            val month = when (parts[1]) {
                "01" -> "Jan"; "02" -> "Feb"; "03" -> "Mar"; "04" -> "Apr"
                "05" -> "May"; "06" -> "Jun"; "07" -> "Jul"; "08" -> "Aug"
                "09" -> "Sep"; "10" -> "Oct"; "11" -> "Nov"; "12" -> "Dec"
                else -> parts[1]
            }
            val day = parts[2].trimStart('0')
            "$month $day"
        } else raw.take(10)
    } catch (_: Exception) {
        raw.take(10)
    }
}

@Composable
fun HistoryScreen(onBack: () -> Unit) {
    var historyItems by remember { mutableStateOf<List<HistoryItem>>(emptyList()) }
    var totalCount by remember { mutableIntStateOf(0) }
    var isLoading by remember { mutableStateOf(true) }
    var errorMessage by remember { mutableStateOf<String?>(null) }
    var selectedVerdictFilter by remember { mutableStateOf("ALL") }
    var searchQuery by remember { mutableStateOf("") }
    val scope = rememberCoroutineScope()

    val filteredItems = remember(historyItems, selectedVerdictFilter, searchQuery) {
        historyItems.filter { item ->
            val matchesVerdict = when (selectedVerdictFilter) {
                "ALL" -> true
                else -> item.verdict.equals(selectedVerdictFilter, ignoreCase = true)
            }
            val matchesSearch = if (searchQuery.isBlank()) {
                true
            } else {
                val q = searchQuery.trim().lowercase()
                (item.claimText?.lowercase()?.contains(q) == true) ||
                (item.summary?.lowercase()?.contains(q) == true) ||
                (item.detailedSummary?.lowercase()?.contains(q) == true) ||
                (item.shortSummary?.lowercase()?.contains(q) == true) ||
                (item.clipId.lowercase().contains(q))
            }
            matchesVerdict && matchesSearch
        }
    }

    val counts = remember(historyItems) {
        val map = mutableMapOf<String, Int>()
        map["ALL"] = historyItems.size
        map["FALSE"] = historyItems.count { it.verdict.equals("FALSE", ignoreCase = true) }
        map["MISLEADING"] = historyItems.count { it.verdict.equals("MISLEADING", ignoreCase = true) }
        map["TRUE"] = historyItems.count { it.verdict.equals("TRUE", ignoreCase = true) }
        map["INCONCLUSIVE"] = historyItems.count { it.verdict.equals("INCONCLUSIVE", ignoreCase = true) }
        map
    }

    fun fetchHistory() {
        scope.launch {
            isLoading = true
            errorMessage = null
            try {
                val response = FactFlowApp.api.getHistory(limit = 1000)
                historyItems = response.results
                totalCount = response.total
            } catch (e: Exception) {
                android.util.Log.e("HistoryScreen", "Failed to fetch history", e)
                errorMessage = e.message ?: "Failed to connect to backend"
            } finally {
                isLoading = false
            }
        }
    }

    LaunchedEffect(Unit) {
        fetchHistory()
    }

    AtmosphericGlowBackground {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 18.dp)
        ) {
            Spacer(Modifier.height(38.dp))

            // Top App Bar
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth()
            ) {
                FactFlowCircleIconButton(onClick = onBack, size = 44.dp) {
                    Icon(
                        Icons.AutoMirrored.Filled.ArrowBack,
                        contentDescription = "Back",
                        tint = FactFlowColors.TextPrimary,
                        modifier = Modifier.size(20.dp)
                    )
                }

                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(
                        "Verification history",
                        fontSize = 17.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = FactFlowColors.TextPrimary
                    )
                    Spacer(Modifier.height(2.dp))
                    Text(
                        if (totalCount > 0) "$totalCount verified clips" else "0 verified clips",
                        fontSize = 12.sp,
                        color = FactFlowColors.TextSecondary
                    )
                }

                FactFlowCircleIconButton(onClick = { fetchHistory() }, size = 44.dp) {
                    Icon(
                        Icons.Default.Refresh,
                        contentDescription = "Refresh",
                        tint = FactFlowColors.TextPrimary,
                        modifier = Modifier.size(20.dp)
                    )
                }
            }

            Spacer(Modifier.height(14.dp))

            // Full-width Search Input Box
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(44.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .background(Color.White.copy(alpha = 0.05f))
                    .border(1.dp, Color.White.copy(alpha = 0.09f), RoundedCornerShape(14.dp))
                    .padding(horizontal = 14.dp),
                contentAlignment = Alignment.CenterStart
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Default.Search,
                        contentDescription = null,
                        tint = FactFlowColors.TextTertiary,
                        modifier = Modifier.size(20.dp)
                    )
                    Spacer(modifier = Modifier.width(10.dp))
                    Box(modifier = Modifier.weight(1f)) {
                        if (searchQuery.isEmpty()) {
                            Text(
                                text = "Search claims, schemes, keywords",
                                fontSize = 13.sp,
                                color = FactFlowColors.TextTertiary
                            )
                        }
                        BasicTextField(
                            value = searchQuery,
                            onValueChange = { searchQuery = it },
                            textStyle = MaterialTheme.typography.bodyMedium.copy(
                                color = FactFlowColors.TextPrimary,
                                fontSize = 13.sp
                            ),
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth(),
                            cursorBrush = SolidColor(FactFlowColors.TextPrimary)
                        )
                    }
                    if (searchQuery.isNotEmpty()) {
                        Box(
                            modifier = Modifier
                                .size(20.dp)
                                .clip(CircleShape)
                                .background(Color.White.copy(alpha = 0.16f))
                                .clickable { searchQuery = "" },
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = "✕",
                                fontSize = 10.sp,
                                color = Color.White,
                                fontWeight = FontWeight.Bold
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(10.dp))

            // Filter Chips Row
            val filterOptions = listOf(
                Pair("ALL", "All"),
                Pair("FALSE", "False"),
                Pair("MISLEADING", "Misleading"),
                Pair("TRUE", "True"),
                Pair("INCONCLUSIVE", "Inconclusive")
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                filterOptions.forEach { (key, label) ->
                    val count = counts[key] ?: 0
                    if (key != "INCONCLUSIVE" || count > 0) {
                        val isSelected = selectedVerdictFilter == key
                        val chipBg = if (isSelected) Color(0x2E96B9FF) else Color.White.copy(alpha = 0.05f)
                        val chipBorder = if (isSelected) Color(0x8096B9FF) else Color.White.copy(alpha = 0.12f)
                        val textColor = if (isSelected) Color.White else FactFlowColors.TextSecondary

                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(99.dp))
                                .background(chipBg)
                                .border(1.dp, chipBorder, RoundedCornerShape(99.dp))
                                .clickable {
                                    selectedVerdictFilter = if (isSelected && key != "ALL") "ALL" else key
                                }
                                .padding(horizontal = 12.dp, vertical = 7.dp)
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    text = label,
                                    fontSize = 13.sp,
                                    fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal,
                                    color = textColor
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    text = "$count",
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.Medium,
                                    color = if (isSelected) Color.White.copy(alpha = 0.9f) else FactFlowColors.TextTertiary
                                )
                            }
                        }
                    }
                }
            }

            Spacer(Modifier.height(12.dp))

            // Main Content Area
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
            ) {
                when {
                    isLoading -> {
                        Column(
                            modifier = Modifier.align(Alignment.Center),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            CircularProgressIndicator(color = FactFlowColors.ButtonPrimaryBg)
                            Spacer(modifier = Modifier.height(12.dp))
                            Text(
                                "Loading verifications...",
                                fontSize = 13.sp,
                                color = FactFlowColors.TextSecondary
                            )
                        }
                    }
                    errorMessage != null -> {
                        Column(
                            modifier = Modifier
                                .align(Alignment.Center)
                                .padding(24.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                "Unable to load history",
                                fontSize = 15.sp,
                                color = FactFlowColors.VerdictFalse,
                                fontWeight = FontWeight.Bold
                            )
                            Spacer(modifier = Modifier.height(6.dp))
                            Text(
                                errorMessage ?: "",
                                fontSize = 12.sp,
                                color = FactFlowColors.TextSecondary,
                                textAlign = TextAlign.Center
                            )
                            Spacer(modifier = Modifier.height(16.dp))
                            Button(onClick = { fetchHistory() }) {
                                Text("Try Again")
                            }
                        }
                    }
                    historyItems.isEmpty() -> {
                        Column(
                            modifier = Modifier
                                .align(Alignment.Center)
                                .padding(32.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                "No verifications yet",
                                fontSize = 16.sp,
                                color = FactFlowColors.TextPrimary,
                                fontWeight = FontWeight.SemiBold
                            )
                            Spacer(modifier = Modifier.height(6.dp))
                            Text(
                                "Record and verify a video clip using the floating bubble to see full reports here.",
                                fontSize = 12.sp,
                                color = FactFlowColors.TextSecondary,
                                textAlign = TextAlign.Center
                            )
                        }
                    }
                    filteredItems.isEmpty() -> {
                        Column(
                            modifier = Modifier
                                .align(Alignment.Center)
                                .padding(32.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                "No matching verifications",
                                fontSize = 16.sp,
                                color = FactFlowColors.TextPrimary,
                                fontWeight = FontWeight.SemiBold
                            )
                            Spacer(modifier = Modifier.height(6.dp))
                            Text(
                                "No verifications match your search query or filter.",
                                fontSize = 12.sp,
                                color = FactFlowColors.TextSecondary,
                                textAlign = TextAlign.Center
                            )
                            Spacer(modifier = Modifier.height(14.dp))
                            OutlinedButton(
                                onClick = {
                                    searchQuery = ""
                                    selectedVerdictFilter = "ALL"
                                }
                            ) {
                                Text("Reset Filters")
                            }
                        }
                    }
                    else -> {
                        LazyColumn(
                            modifier = Modifier.fillMaxSize(),
                            contentPadding = PaddingValues(top = 2.dp, bottom = 32.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            items(filteredItems, key = { it.clipId }) { item ->
                                HistoryCard(item)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun HistoryCard(item: HistoryItem) {
    val context = LocalContext.current
    var expanded by remember { mutableStateOf(false) }

    val displayClaim = item.claimText?.takeIf { it.isNotBlank() } ?: "Clip ID: ${item.clipId}"
    val explanation = item.detailedSummary ?: item.summary ?: item.shortSummary ?: "No explanation recorded."
    val confidence = item.confidence ?: 0

    FactFlowFlatCard(
        modifier = Modifier.fillMaxWidth(),
        cornerRadius = 18.dp,
        onClick = { expanded = !expanded }
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .animateContentSize(animationSpec = tween(durationMillis = 250))
                .padding(14.dp)
        ) {
            // Header Row: Verdict Chip + Share Button + Date
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                FactFlowVerdictChip(verdict = item.verdict, isSmall = true)

                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    // Frosted Share Pill Button (.mini in CSS)
                    Row(
                        modifier = Modifier
                            .clip(RoundedCornerShape(99.dp))
                            .background(Color.White.copy(alpha = 0.07f))
                            .border(1.dp, Color.White.copy(alpha = 0.12f), RoundedCornerShape(99.dp))
                            .clickable {
                                val shareText = FactCheckShareHelper.formatShareMessage(
                                    claimText = displayClaim,
                                    verdict = item.verdict,
                                    confidence = item.confidence,
                                    summary = explanation,
                                    sources = item.sources
                                )
                                FactCheckShareHelper.shareFactCheck(context, shareText, displayClaim)
                            }
                            .padding(horizontal = 10.dp, vertical = 3.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Text(
                            text = "Share",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                            color = FactFlowColors.TextSecondary
                        )
                        Icon(
                            imageVector = Icons.Default.Share,
                            contentDescription = null,
                            tint = FactFlowColors.TextSecondary,
                            modifier = Modifier.size(11.dp)
                        )
                    }

                    // Formatted Date
                    Text(
                        text = formatDisplayDate(item.generatedAt),
                        fontSize = 12.sp,
                        color = FactFlowColors.TextTertiary
                    )
                }
            }

            Spacer(modifier = Modifier.height(8.dp))

            // Serif Claim Text
            Text(
                text = displayClaim,
                fontFamily = FontFamily.Serif,
                fontSize = 14.sp,
                fontWeight = FontWeight.Medium,
                color = FactFlowColors.TextPrimary,
                lineHeight = 19.sp,
                maxLines = if (expanded) Int.MAX_VALUE else 3,
                overflow = TextOverflow.Ellipsis
            )

            Spacer(modifier = Modifier.height(10.dp))

            // Confidence Progress Bar Row
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                ConfidenceProgressBar(
                    progress = confidence / 100f,
                    verdict = item.verdict,
                    modifier = Modifier.weight(1f)
                )
                Text(
                    text = "$confidence% · ${if (expanded) "Tap to collapse" else "Tap to expand"}",
                    fontSize = 12.sp,
                    color = FactFlowColors.TextTertiary
                )
            }

            // EXPANDED CONTENT
            if (expanded) {
                Spacer(modifier = Modifier.height(14.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(1.dp)
                        .background(Color.White.copy(alpha = 0.10f))
                )
                Spacer(modifier = Modifier.height(12.dp))

                // Explanation & Analysis
                Text(
                    text = "EXPLANATION & ANALYSIS",
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    letterSpacing = 1.2.sp,
                    color = FactFlowColors.TextTertiary
                )
                Spacer(modifier = Modifier.height(6.dp))
                Text(
                    text = explanation,
                    fontSize = 13.sp,
                    color = FactFlowColors.TextSecondary,
                    lineHeight = 19.sp,
                    textAlign = TextAlign.Justify,
                )

                Spacer(modifier = Modifier.height(14.dp))

                // Sources Section
                val sources = item.sources
                Text(
                    text = if (sources.isEmpty()) "SOURCES" else "SOURCES (${sources.size})",
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    letterSpacing = 1.2.sp,
                    color = FactFlowColors.TextTertiary
                )
                Spacer(modifier = Modifier.height(8.dp))

                if (sources.isEmpty()) {
                    Text(
                        text = "No external web sources referenced for this verification.",
                        fontSize = 12.sp,
                        color = FactFlowColors.TextTertiary
                    )
                } else {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        sources.forEach { source ->
                            SourceLinkRow(source)
                        }
                    }
                }

                Spacer(modifier = Modifier.height(10.dp))
                Text(
                    text = "Clip: ${item.clipId.take(13)}...",
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    color = FactFlowColors.TextTertiary.copy(alpha = 0.6f)
                )
            }
        }
    }
}

@Composable
fun SourceLinkRow(source: Source) {
    val context = LocalContext.current
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(Color.White.copy(alpha = 0.05f))
            .border(1.dp, Color.White.copy(alpha = 0.10f), RoundedCornerShape(10.dp))
            .clickable {
                try {
                    var url = source.url.trim()
                    if (url.isNotBlank()) {
                        if (!url.startsWith("http://") && !url.startsWith("https://")) {
                            url = "https://$url"
                        }
                        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                            flags = Intent.FLAG_ACTIVITY_NEW_TASK
                        }
                        context.startActivity(intent)
                    } else {
                        Toast.makeText(context, "No URL available for this source", Toast.LENGTH_SHORT).show()
                    }
                } catch (e: Exception) {
                    Toast.makeText(context, "Unable to open source URL", Toast.LENGTH_SHORT).show()
                }
            }
            .padding(horizontal = 12.dp, vertical = 9.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = source.name.ifBlank { "Source Link" },
                    fontSize = 12.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = FactFlowColors.TextPrimary
                )
                if (source.url.isNotBlank()) {
                    Text(
                        text = source.url,
                        fontSize = 11.sp,
                        color = Color(0xFF9DB8FF),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
            Spacer(modifier = Modifier.width(8.dp))
            Text(
                text = "↗",
                fontWeight = FontWeight.Bold,
                color = Color(0xFF9DB8FF),
                fontSize = 14.sp
            )
        }
    }
}
