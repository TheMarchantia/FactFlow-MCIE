package com.factflow.network

import com.factflow.FactFlowApp
import kotlinx.coroutines.delay
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.MultipartBody
import okhttp3.RequestBody.Companion.asRequestBody
import java.io.File
import java.io.IOException

sealed class PipelineResult {
    data class Success(val verdict: VerdictResponse) : PipelineResult()
    data class Failure(val message: String) : PipelineResult()
}

/**
 * Drives one clip through the full backend pipeline: upload -> poll /status
 * until completed/failed -> fetch /verdict. This was previously an empty
 * no-op function; nothing ever actually called the API before this fix.
 *
 * This is a plain suspend function (not a callback API) so it can be driven
 * from a coroutine started in BubbleService.
 */
object UploadManager {

    private const val POLL_INTERVAL_MS = 500L
    private const val MAX_POLLS = 300 // ~150s ceiling so we never poll forever or timeout prematurely on CPU

    // SET TO FALSE TO CALL THE REAL BACKEND
    private const val USE_MOCK = false

    suspend fun uploadAndAwaitVerdict(
        file: File,
        audioFile: File? = null,
        onStageUpdate: (String) -> Unit = {}
    ): PipelineResult {
        if (USE_MOCK) {
            return simulateMockPipeline(onStageUpdate)
        }
        
        android.util.Log.d("UploadManager", "Starting REAL upload for file: ${file.absolutePath}, audio=${audioFile?.name}")
        onStageUpdate("Uploading...")
        val clipId = try {
            val requestFile = file.asRequestBody("video/mp4".toMediaTypeOrNull())
            val part = MultipartBody.Part.createFormData("file", file.name, requestFile)
            val audioPart = audioFile?.takeIf { it.exists() && it.length() > 0 }?.let {
                val req = it.asRequestBody("audio/wav".toMediaTypeOrNull())
                MultipartBody.Part.createFormData("audio", it.name, req)
            }
            val resp = FactFlowApp.api.uploadClip(part, audioPart)
            android.util.Log.d("UploadManager", "Upload successful! ClipID: ${resp.clipId}")
            resp.clipId
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: IOException) {
            android.util.Log.e("UploadManager", "Network error during upload", e)
            return PipelineResult.Failure("Upload failed (network): ${e.message}")
        } catch (e: Exception) {
            android.util.Log.e("UploadManager", "Unexpected error during upload", e)
            return PipelineResult.Failure("Upload failed: ${e.message}")
        }

        return pollUntilVerdict(clipId, onStageUpdate)
    }

    suspend fun uploadCaptureAndAwaitVerdict(
        audioFile: File?,
        keyframeFiles: List<File>,
        uiText: String? = null,
        onStageUpdate: (String) -> Unit = {}
    ): PipelineResult {
        if (USE_MOCK) {
            return simulateMockPipeline(onStageUpdate)
        }

        android.util.Log.d("UploadManager", "Starting CAPTURE upload: ${keyframeFiles.size} frames, audio=${audioFile?.name}")
        onStageUpdate("Uploading...")

        val clipId = try {
            val audioPart = audioFile?.takeIf { it.exists() && it.length() > 0 }?.let {
                val req = it.asRequestBody("audio/mp4".toMediaTypeOrNull())
                MultipartBody.Part.createFormData("audio", it.name, req)
            }

            val keyframeParts = keyframeFiles.filter { it.exists() && it.length() > 0 }.mapIndexed { idx, f ->
                val req = f.asRequestBody("image/jpeg".toMediaTypeOrNull())
                MultipartBody.Part.createFormData("keyframes", f.name, req)
            }

            if (keyframeParts.isEmpty()) {
                return PipelineResult.Failure("No screenshots were captured.")
            }

            val textBody = uiText?.takeIf { it.isNotBlank() }?.let {
                okhttp3.RequestBody.create("text/plain".toMediaTypeOrNull(), it)
            }

            val resp = FactFlowApp.api.uploadCapture(audioPart, keyframeParts, textBody)
            android.util.Log.d("UploadManager", "Capture upload successful! ClipID: ${resp.clipId}")
            resp.clipId
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: IOException) {
            android.util.Log.e("UploadManager", "Network error during capture upload", e)
            return PipelineResult.Failure("Upload failed (network): ${e.message}")
        } catch (e: Exception) {
            android.util.Log.e("UploadManager", "Unexpected error during capture upload", e)
            return PipelineResult.Failure("Upload failed: ${e.message}")
        }

        return pollUntilVerdict(clipId, onStageUpdate)
    }

    private suspend fun pollUntilVerdict(clipId: String, onStageUpdate: (String) -> Unit): PipelineResult {
        repeat(MAX_POLLS) { pollCount ->
            delay(POLL_INTERVAL_MS)
            android.util.Log.d("UploadManager", "Polling status for $clipId (Attempt ${pollCount + 1})")
            val statusResp = try {
                FactFlowApp.api.getClipStatus(clipId)
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                android.util.Log.e("UploadManager", "Status check failed", e)
                return PipelineResult.Failure("Status check failed: ${e.message}")
            }

            statusResp.stage?.let { stage ->
                if (stage.contains("429") || statusResp.errorMessage?.contains("429") == true) {
                    onStageUpdate("429")
                } else if (stage.contains("503") || statusResp.errorMessage?.contains("503") == true) {
                    onStageUpdate("503")
                } else {
                    onStageUpdate(stage)
                }
            }

            when (statusResp.status) {
                "completed" -> {
                    android.util.Log.d("UploadManager", "Processing complete. Fetching final verdict.")
                    onStageUpdate("Fetching verdict...")
                    return try {
                        val verdict = FactFlowApp.api.getVerdict(clipId)
                        android.util.Log.d("UploadManager", "Verdict received successfully")
                        val firstClaim = verdict.claims.firstOrNull()
                        if (firstClaim?.summary?.contains("429") == true) {
                            PipelineResult.Failure("Error 429: API Rate Limit Exceeded.")
                        } else if (firstClaim?.summary?.contains("503") == true) {
                            PipelineResult.Failure("Error 503: Service Unavailable.")
                        } else {
                            PipelineResult.Success(verdict)
                        }
                    } catch (e: Exception) {
                        android.util.Log.e("UploadManager", "Final verdict fetch failed", e)
                        PipelineResult.Failure("Fetching verdict failed: ${e.message}")
                    }
                }
                "failed" -> {
                    val errMsg = statusResp.errorMessage ?: "Processing failed on server"
                    android.util.Log.e("UploadManager", "Backend reported 'failed' status for $clipId: $errMsg")
                    if (errMsg.contains("429")) {
                        return PipelineResult.Failure("Error 429: API Quota Exceeded.")
                    } else if (errMsg.contains("503")) {
                        return PipelineResult.Failure("Error 503: Service Unavailable.")
                    }
                    return PipelineResult.Failure("Processing failed on the server (clip $clipId).")
                }
                else -> { /* still processing -- keep polling */ }
            }
        }
        android.util.Log.e("UploadManager", "Polling timed out for $clipId after ${MAX_POLLS * POLL_INTERVAL_MS / 1000}s.")
        return PipelineResult.Failure("Timed out waiting for a verdict (clip $clipId).")
    }

    private suspend fun simulateMockPipeline(onStageUpdate: (String) -> Unit): PipelineResult {
        onStageUpdate("Uploading")
        delay(2000)
        onStageUpdate("Analyzing")
        delay(2000)
        onStageUpdate("FactCheck")
        delay(2000)
        onStageUpdate("Done")
        delay(500)

        return PipelineResult.Success(getMockVerdict())
    }

    private fun getMockVerdict(): VerdictResponse {
        return VerdictResponse(
            clipId = "mock_clip_${System.currentTimeMillis()}",
            claims = listOf(
                ClaimVerdict(
                    claimText = "A flood occurred in Mumbai yesterday.",
                    verdict = "FALSE",
                    confidence = 92,
                    summary = "Social media posts claim a massive flood hit Mumbai yesterday. However, official meteorological records and local news reports confirm there was only light rain, and no flooding was reported by disaster management authorities.",
                    sources = listOf(
                        Source("Mumbai Met Dept", "https://example.com/weather"),
                        Source("Local News Network", "https://example.com/news")
                    )
                )
            )
        )
    }
}
