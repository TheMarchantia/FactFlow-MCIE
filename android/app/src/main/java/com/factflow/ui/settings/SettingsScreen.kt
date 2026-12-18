package com.factflow.ui.settings

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.widget.Toast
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.factflow.FactFlowApp
import com.factflow.ui.components.AtmosphericGlowBackground
import com.factflow.ui.components.FactFlowCircleIconButton
import com.factflow.ui.components.FactFlowColors
import com.factflow.ui.components.FactFlowVerdictChip
import com.factflow.ui.components.GlassBox
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val scrollState = rememberScrollState()

    var baseUrl by remember { mutableStateOf(FactFlowApp.getBaseUrl()) }
    var apiKey by remember { mutableStateOf(FactFlowApp.getApiKey()) }
    var showApiKey by remember { mutableStateOf(false) }
    var selectedModel by remember { mutableStateOf(FactFlowApp.getSelectedModel()) }
    var searchEnabled by remember { mutableStateOf(FactFlowApp.isSearchEnabled()) }

    var testStatus by remember { mutableStateOf<String?>(null) }
    var isTesting by remember { mutableStateOf(false) }

    val models = listOf(
        "gemini-flash-lite-latest" to "Flash Lite · fastest, free tier safe",
        "gemini-3.5-flash" to "3.5 Flash · balanced high accuracy",
        "gemini-3.8-flash" to "3.8 Flash · deep reasoning flagship",
    )
    var modelDropdownExpanded by remember { mutableStateOf(false) }

    // Permissions check
    val hasOverlay = Settings.canDrawOverlays(context)
    val hasMic = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    AtmosphericGlowBackground {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 20.dp)
                .verticalScroll(scrollState)
        ) {
            Spacer(Modifier.height(38.dp))

            // Top App Bar
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth()
            ) {
                FactFlowCircleIconButton(
                    onClick = onBack,
                    size = 40.dp
                ) {
                    Icon(
                        Icons.AutoMirrored.Filled.ArrowBack,
                        contentDescription = "Back",
                        tint = FactFlowColors.TextPrimary,
                        modifier = Modifier.size(20.dp)
                    )
                }
                Spacer(Modifier.width(14.dp))
                Column {
                    Text(
                        "Settings",
                        fontSize = 22.sp,
                        fontWeight = FontWeight.SemiBold,
                        letterSpacing = (-0.02).sp,
                        color = FactFlowColors.TextPrimary
                    )
                    Spacer(Modifier.height(2.dp))
                    Text(
                        "Configure backend server & AI",
                        fontSize = 12.sp,
                        color = FactFlowColors.TextSecondary
                    )
                }
            }

            Spacer(Modifier.height(22.dp))

            // ==========================================
            // 1. SERVER & CONNECTION
            // ==========================================
            Text(
                "SERVER CONNECTION",
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.2.sp,
                color = FactFlowColors.TextTertiary
            )
            Spacer(Modifier.height(10.dp))

            GlassBox(modifier = Modifier.fillMaxWidth(), cornerRadius = 22.dp) {
                Column(modifier = Modifier.padding(18.dp)) {
                    Text(
                        "Connection presets",
                        fontSize = 12.sp,
                        color = FactFlowColors.TextSecondary,
                        fontWeight = FontWeight.Medium
                    )
                    Spacer(Modifier.height(8.dp))

                    // Presets Pills Row
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        val isUsb = baseUrl.contains("127.0.0.1")
                        val isWifi = baseUrl.contains("192.168.")
                        val isEmu = baseUrl.contains("10.0.2.2")

                        listOf(
                            Triple("USB", "http://127.0.0.1:8000", isUsb),
                            Triple("Wi-Fi IP", "http://192.168.0.102:8000", isWifi),
                            Triple("Emulator", "http://10.0.2.2:8000", isEmu),
                        ).forEach { (label, url, isActive) ->
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .height(38.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(
                                        if (isActive) Color(0x2E96B9FF) else Color.White.copy(alpha = 0.05f)
                                    )
                                    .border(
                                        width = 1.dp,
                                        color = if (isActive) Color(0x8096B9FF) else Color.White.copy(alpha = 0.12f),
                                        shape = RoundedCornerShape(12.dp)
                                    )
                                    .clickable {
                                        baseUrl = url
                                        FactFlowApp.setBaseUrl(baseUrl)
                                        testStatus = null
                                    },
                                contentAlignment = Alignment.Center
                            ) {
                                Text(
                                    text = label,
                                    fontSize = 13.sp,
                                    color = if (isActive) Color.White else FactFlowColors.TextSecondary,
                                    fontWeight = if (isActive) FontWeight.SemiBold else FontWeight.Normal
                                )
                            }
                        }
                    }

                    Spacer(Modifier.height(14.dp))

                    val isUrlValid = FactFlowApp.sanitizeUrl(baseUrl) != null

                    Text(
                        "Backend URL (or Cloudflare link)",
                        fontSize = 12.sp,
                        color = FactFlowColors.TextSecondary
                    )
                    Spacer(Modifier.height(6.dp))

                    OutlinedTextField(
                        value = baseUrl,
                        onValueChange = {
                            baseUrl = it
                            testStatus = null
                            if (FactFlowApp.sanitizeUrl(it) != null) {
                                FactFlowApp.setBaseUrl(it)
                            }
                        },
                        singleLine = true,
                        isError = baseUrl.isNotBlank() && !isUrlValid,
                        supportingText = {
                            if (baseUrl.isNotBlank() && !isUrlValid) {
                                Text(
                                    "Invalid URL format (e.g. http://10.0.2.2:8000)",
                                    color = FactFlowColors.VerdictFalse,
                                    fontSize = 11.sp
                                )
                            }
                        },
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = Color(0x8096B9FF),
                            unfocusedBorderColor = Color.White.copy(alpha = 0.14f),
                            focusedContainerColor = Color.White.copy(alpha = 0.05f),
                            unfocusedContainerColor = Color.White.copy(alpha = 0.05f),
                            focusedTextColor = FactFlowColors.TextPrimary,
                            unfocusedTextColor = FactFlowColors.TextPrimary,
                            errorBorderColor = FactFlowColors.VerdictFalse
                        )
                    )

                    Spacer(Modifier.height(12.dp))

                    // Test Connection Row
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Button(
                            onClick = {
                                scope.launch {
                                    isTesting = true
                                    testStatus = "Pinging..."
                                    try {
                                        val applied = FactFlowApp.setBaseUrl(baseUrl)
                                        if (!applied) {
                                            testStatus = "Invalid URL"
                                            return@launch
                                        }
                                        val res = FactFlowApp.api.getHistory(limit = 1)
                                        testStatus = "Connected"
                                    } catch (e: Exception) {
                                        testStatus = "Failed"
                                    } finally {
                                        isTesting = false
                                    }
                                }
                            },
                            enabled = !isTesting && isUrlValid,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier.height(40.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = FactFlowColors.ButtonPrimaryBg,
                                contentColor = FactFlowColors.ButtonPrimaryText,
                                disabledContainerColor = Color.White.copy(alpha = 0.2f),
                                disabledContentColor = Color.White.copy(alpha = 0.5f)
                            )
                        ) {
                            Text(
                                if (isTesting) "Connecting..." else "Test connection",
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = FactFlowColors.ButtonPrimaryText
                            )
                        }

                        testStatus?.let { status ->
                            if (status == "Connected") {
                                Row(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(99.dp))
                                        .background(FactFlowColors.VerdictTrue.copy(alpha = 0.16f))
                                        .padding(horizontal = 9.dp, vertical = 4.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    Icon(
                                        Icons.Default.Check,
                                        contentDescription = null,
                                        tint = FactFlowColors.VerdictTrue,
                                        modifier = Modifier.size(13.dp)
                                    )
                                    Text(
                                        "Connected",
                                        color = FactFlowColors.VerdictTrue,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                }
                            } else {
                                Text(
                                    text = status,
                                    fontSize = 12.sp,
                                    color = if (status.contains("Pinging")) FactFlowColors.TextSecondary else FactFlowColors.VerdictFalse,
                                    fontWeight = FontWeight.Medium,
                                    modifier = Modifier.padding(start = 8.dp)
                                )
                            }
                        }
                    }
                }
            }

            Spacer(Modifier.height(22.dp))

            // ==========================================
            // 2. AI REASONING & GEMINI SETTINGS
            // ==========================================
            Text(
                "AI REASONING ENGINE",
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.2.sp,
                color = FactFlowColors.TextTertiary
            )
            Spacer(Modifier.height(10.dp))

            GlassBox(modifier = Modifier.fillMaxWidth(), cornerRadius = 22.dp) {
                Column(modifier = Modifier.padding(18.dp)) {
                    Text(
                        "Gemini intelligence model",
                        fontSize = 12.sp,
                        color = FactFlowColors.TextSecondary,
                        fontWeight = FontWeight.Medium
                    )
                    Spacer(Modifier.height(6.dp))

                    // Model Dropdown
                    ExposedDropdownMenuBox(
                        expanded = modelDropdownExpanded,
                        onExpandedChange = { modelDropdownExpanded = it },
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        OutlinedTextField(
                            value = models.firstOrNull { it.first == selectedModel }?.second ?: selectedModel,
                            onValueChange = {},
                            readOnly = true,
                            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = modelDropdownExpanded) },
                            modifier = Modifier.menuAnchor().fillMaxWidth(),
                            shape = RoundedCornerShape(14.dp),
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = Color(0x8096B9FF),
                                unfocusedBorderColor = Color.White.copy(alpha = 0.14f),
                                focusedContainerColor = Color.White.copy(alpha = 0.05f),
                                unfocusedContainerColor = Color.White.copy(alpha = 0.05f),
                                focusedTextColor = FactFlowColors.TextPrimary,
                                unfocusedTextColor = FactFlowColors.TextPrimary
                            )
                        )
                        ExposedDropdownMenu(
                            expanded = modelDropdownExpanded,
                            onDismissRequest = { modelDropdownExpanded = false },
                            modifier = Modifier.background(Color(0xFF10182E))
                        ) {
                            models.forEach { (modelId, label) ->
                                DropdownMenuItem(
                                    text = { Text(label, color = FactFlowColors.TextPrimary, fontSize = 13.sp) },
                                    onClick = {
                                        selectedModel = modelId
                                        FactFlowApp.setSelectedModel(modelId)
                                        modelDropdownExpanded = false
                                        Toast.makeText(context, "Model set to $modelId", Toast.LENGTH_SHORT).show()
                                    }
                                )
                            }
                        }
                    }

                    Spacer(Modifier.height(14.dp))

                    // Custom API Key
                    Text(
                        "Custom Gemini API key",
                        fontSize = 12.sp,
                        color = FactFlowColors.TextSecondary,
                        fontWeight = FontWeight.Medium
                    )
                    Spacer(Modifier.height(6.dp))

                    OutlinedTextField(
                        value = apiKey,
                        onValueChange = {
                            apiKey = it
                            FactFlowApp.setApiKey(it)
                        },
                        placeholder = { Text("Optional", color = FactFlowColors.TextTertiary) },
                        singleLine = true,
                        visualTransformation = if (showApiKey) VisualTransformation.None else PasswordVisualTransformation(),
                        trailingIcon = {
                            IconButton(onClick = { showApiKey = !showApiKey }) {
                                Icon(
                                    if (showApiKey) Icons.Default.Info else Icons.Default.Lock,
                                    contentDescription = "Toggle visibility",
                                    tint = FactFlowColors.TextSecondary,
                                    modifier = Modifier.size(18.dp)
                                )
                            }
                        },
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = Color(0x8096B9FF),
                            unfocusedBorderColor = Color.White.copy(alpha = 0.14f),
                            focusedContainerColor = Color.White.copy(alpha = 0.05f),
                            unfocusedContainerColor = Color.White.copy(alpha = 0.05f),
                            focusedTextColor = FactFlowColors.TextPrimary,
                            unfocusedTextColor = FactFlowColors.TextPrimary
                        )
                    )

                    Spacer(Modifier.height(6.dp))
                    Text(
                        "Get a free key at aistudio.google.com/app/apikey",
                        fontSize = 12.sp,
                        color = Color(0xFF9DB8FF)
                    )

                    Spacer(Modifier.height(14.dp))
                    HorizontalDivider(color = Color.White.copy(alpha = 0.10f))
                    Spacer(Modifier.height(14.dp))

                    // Live Google Search Switch
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                "Live Google Search grounding",
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 14.sp,
                                color = FactFlowColors.TextPrimary
                            )
                            Spacer(Modifier.height(2.dp))
                            Text(
                                if (searchEnabled) "Grounds claims with real-time web search"
                                else "Fast offline reasoning, zero 429 quota errors",
                                fontSize = 12.sp,
                                color = FactFlowColors.TextSecondary
                            )
                        }
                        Switch(
                            checked = searchEnabled,
                            onCheckedChange = {
                                searchEnabled = it
                                FactFlowApp.setSearchEnabled(it)
                            },
                            colors = SwitchDefaults.colors(
                                checkedThumbColor = FactFlowColors.ButtonPrimaryBg,
                                checkedTrackColor = FactFlowColors.VerdictTrue.copy(alpha = 0.5f),
                                uncheckedThumbColor = FactFlowColors.TextSecondary,
                                uncheckedTrackColor = Color.White.copy(alpha = 0.10f),
                                uncheckedBorderColor = Color.White.copy(alpha = 0.16f)
                            )
                        )
                    }
                }
            }

            Spacer(Modifier.height(22.dp))

            // ==========================================
            // 3. PERMISSIONS & OVERLAY
            // ==========================================
            Text(
                "SYSTEM PERMISSIONS",
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.2.sp,
                color = FactFlowColors.TextTertiary
            )
            Spacer(Modifier.height(10.dp))

            GlassBox(modifier = Modifier.fillMaxWidth(), cornerRadius = 22.dp) {
                Column(modifier = Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    // Overlay Permission
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                if (hasOverlay) Icons.Default.CheckCircle else Icons.Default.Warning,
                                contentDescription = null,
                                tint = if (hasOverlay) FactFlowColors.VerdictTrue else Color(0xFFFFA726),
                                modifier = Modifier.size(20.dp)
                            )
                            Spacer(Modifier.width(10.dp))
                            Column {
                                Text("Display Over Other Apps", fontSize = 13.sp, color = FactFlowColors.TextPrimary, fontWeight = FontWeight.Medium)
                                Text(if (hasOverlay) "Granted" else "Action required for floating bubble", fontSize = 11.sp, color = FactFlowColors.TextTertiary)
                            }
                        }
                        if (!hasOverlay) {
                            TextButton(onClick = {
                                context.startActivity(
                                    Intent(
                                        Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                                        Uri.parse("package:${context.packageName}")
                                    )
                                )
                            }) {
                                Text("Enable", fontSize = 12.sp, color = Color(0xFF8B9BFF))
                            }
                        }
                    }

                    HorizontalDivider(color = Color.White.copy(alpha = 0.08f))

                    // Audio Permission
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                if (hasMic) Icons.Default.CheckCircle else Icons.Default.Warning,
                                contentDescription = null,
                                tint = if (hasMic) FactFlowColors.VerdictTrue else Color(0xFFFFA726),
                                modifier = Modifier.size(20.dp)
                            )
                            Spacer(Modifier.width(10.dp))
                            Column {
                                Text("Microphone / Audio Capture", fontSize = 13.sp, color = FactFlowColors.TextPrimary, fontWeight = FontWeight.Medium)
                                Text(if (hasMic) "Granted" else "Required for speech transcription", fontSize = 11.sp, color = FactFlowColors.TextTertiary)
                            }
                        }
                    }
                }
            }

            Spacer(Modifier.height(22.dp))

            // ==========================================
            // 4. ABOUT & PRIVACY
            // ==========================================
            Text(
                "ABOUT & PRIVACY",
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.2.sp,
                color = FactFlowColors.TextTertiary
            )
            Spacer(Modifier.height(10.dp))

            GlassBox(modifier = Modifier.fillMaxWidth(), cornerRadius = 22.dp) {
                Column(modifier = Modifier.padding(18.dp)) {
                    Text(
                        "FactFlow Mobile v2.1.0",
                        fontWeight = FontWeight.Bold,
                        fontSize = 14.sp,
                        color = FactFlowColors.TextPrimary
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        "Multimodal Claim Intelligence Engine (MCIE) with real-time video transcription, visual grounding, and LLM reasoning.",
                        fontSize = 12.sp,
                        color = FactFlowColors.TextSecondary,
                        lineHeight = 18.sp
                    )

                    Spacer(Modifier.height(12.dp))
                    HorizontalDivider(color = Color.White.copy(alpha = 0.08f))
                    Spacer(Modifier.height(12.dp))

                    Text(
                        "🔒 Privacy Commitment:",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = FactFlowColors.VerdictTrue
                    )
                    Spacer(Modifier.height(2.dp))
                    Text(
                        "Captured screen clips and audio snippets are processed in memory and discarded. No private personal data or recorded videos are stored permanently.",
                        fontSize = 11.sp,
                        color = FactFlowColors.TextTertiary,
                        lineHeight = 16.sp
                    )
                }
            }

            Spacer(Modifier.height(40.dp))
        }
    }
}
