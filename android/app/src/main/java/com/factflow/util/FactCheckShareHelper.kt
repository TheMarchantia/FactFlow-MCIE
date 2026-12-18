package com.factflow.util

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.widget.Toast
import com.factflow.network.Source

/**
 * Utility for formatting and sharing verification results across social media,
 * messaging apps (WhatsApp, Telegram), or copying to clipboard.
 */
object FactCheckShareHelper {

    /**
     * Formats a crisp, readable fact-checking summary suitable for sharing on
     * WhatsApp, Telegram, X, or email.
     */
    fun formatShareMessage(
        claimText: String,
        verdict: String,
        confidence: Int?,
        summary: String,
        sources: List<Source> = emptyList()
    ): String {
        val vUpper = verdict.uppercase()
        val (badge, note) = when (vUpper) {
            "TRUE" -> "✅ TRUE" to "Factually verified & accurate"
            "FALSE" -> "❌ FALSE" to "Refuted / demonstrably false"
            "MISLEADING" -> "⚠️ MISLEADING" to "Deceptive context / unauthorized claims"
            else -> "❓ INCONCLUSIVE" to "Unverified / insufficient public evidence"
        }
        val confText = if (confidence != null && confidence > 0) " (Confidence: $confidence%)" else ""

        val sb = StringBuilder()
        sb.append("🔍 FactFlow Verification Report\n")
        sb.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")
        sb.append("📌 Claim:\n\"${claimText.trim()}\"\n\n")
        sb.append("⚖️ Verdict: $badge$confText\n")
        sb.append("   • $note\n\n")
        sb.append("💡 Key Finding:\n${summary.trim()}\n")

        val validSources = sources.filter { it.url.isNotBlank() }
        if (validSources.isNotEmpty()) {
            sb.append("\n🔗 Verified Sources:\n")
            validSources.take(3).forEach { s ->
                val name = s.name.ifBlank { "Source" }
                sb.append("• $name: ${s.url.trim()}\n")
            }
        }

        sb.append("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
        sb.append("Verified by FactFlow AI Multimodal Fact-Checking")
        return sb.toString()
    }

    /**
     * Launches Android's native share sheet. If no target apps are available,
     * copies the formatted message to clipboard as a fallback.
     */
    fun shareFactCheck(context: Context, shareText: String, claimTitle: String = "FactFlow Verification") {
        try {
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_SUBJECT, "FactFlow Fact-Check: $claimTitle")
                putExtra(Intent.EXTRA_TEXT, shareText)
            }
            val chooserIntent = Intent.createChooser(sendIntent, "Share Fact-Check Report via").apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(chooserIntent)
        } catch (e: Exception) {
            copyToClipboard(context, shareText)
        }
    }

    /**
     * Copies the text to the Android system clipboard with a confirmation Toast.
     */
    fun copyToClipboard(context: Context, text: String) {
        val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        val clip = ClipData.newPlainText("FactFlow Fact-Check", text)
        clipboard.setPrimaryClip(clip)
        Toast.makeText(context, "Fact-check copied to clipboard!", Toast.LENGTH_SHORT).show()
    }
}
