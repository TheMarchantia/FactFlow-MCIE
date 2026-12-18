package com.factflow.capture

import android.content.Context
import android.media.MediaRecorder
import android.os.Build
import android.util.Log
import java.io.File

/**
 * Lightweight background microphone recorder for capturing the reel/short speaker audio.
 * Runs completely independent of video encoding or screen projection.
 */
object AudioCaptureManager {

    private const val TAG = "AudioCaptureManager"
    private var mediaRecorder: MediaRecorder? = null
    private var currentOutputFile: File? = null

    fun startRecording(context: Context): Boolean {
        if (mediaRecorder != null) {
            Log.w(TAG, "Recording already in progress.")
            return true
        }

        val file = File(context.cacheDir, "factflow_audio_${System.currentTimeMillis()}.m4a")
        currentOutputFile = file

        val recorder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            MediaRecorder(context)
        } else {
            @Suppress("DEPRECATION") MediaRecorder()
        }

        return try {
            recorder.setAudioSource(MediaRecorder.AudioSource.MIC)
            recorder.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
            recorder.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
            recorder.setAudioSamplingRate(44100)
            recorder.setAudioEncodingBitRate(128000)
            recorder.setOutputFile(file.absolutePath)
            recorder.prepare()
            recorder.start()
            mediaRecorder = recorder
            Log.i(TAG, "Audio recording started successfully: ${file.name}")
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to start audio recording", e)
            runCatching { recorder.reset() }
            runCatching { recorder.release() }
            mediaRecorder = null
            file.delete()
            currentOutputFile = null
            false
        }
    }

    fun stopRecording(): File? {
        val recorder = mediaRecorder
        val file = currentOutputFile

        if (recorder == null || file == null) {
            Log.w(TAG, "No active audio recording to stop.")
            return null
        }

        return try {
            recorder.stop()
            Log.i(TAG, "Audio recording stopped. File size: ${file.length() / 1024} KB")
            if (file.exists() && file.length() > 0) file else null
        } catch (e: Exception) {
            Log.e(TAG, "Error stopping audio recording", e)
            file.delete()
            null
        } finally {
            runCatching { recorder.reset() }
            runCatching { recorder.release() }
            mediaRecorder = null
            currentOutputFile = null
        }
    }

    fun isRecording(): Boolean = mediaRecorder != null
}
