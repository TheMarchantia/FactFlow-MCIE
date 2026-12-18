package com.factflow.capture

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioPlaybackCaptureConfiguration
import android.media.AudioRecord
import android.media.projection.MediaProjection
import android.os.Build
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

class InternalAudioRecorder(private val mediaProjection: MediaProjection) {

    private var audioRecord: AudioRecord? = null
    private var recordingThread: Thread? = null
    @Volatile private var isRecording = false
    private var currentFile: File? = null

    companion object {
        private const val TAG = "InternalAudioRecorder"
        const val SAMPLE_RATE = 16000
        const val CHANNELS = 1
        const val BITS_PER_SAMPLE = 16
    }

    @SuppressLint("MissingPermission")
    fun start(outputWavFile: File): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            Log.w(TAG, "AudioPlaybackCaptureConfiguration requires Android 10+ (API 29+)")
            return false
        }

        try {
            val config = AudioPlaybackCaptureConfiguration.Builder(mediaProjection)
                .addMatchingUsage(AudioAttributes.USAGE_MEDIA)
                .addMatchingUsage(AudioAttributes.USAGE_GAME)
                .addMatchingUsage(AudioAttributes.USAGE_UNKNOWN)
                .build()

            val channelConfig = AudioFormat.CHANNEL_IN_MONO
            val audioFormat = AudioFormat.ENCODING_PCM_16BIT
            val minBufSize = AudioRecord.getMinBufferSize(SAMPLE_RATE, channelConfig, audioFormat)
            val bufferSize = maxOf(minBufSize * 2, 4096)

            val record = AudioRecord.Builder()
                .setAudioPlaybackCaptureConfig(config)
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(audioFormat)
                        .setSampleRate(SAMPLE_RATE)
                        .setChannelMask(channelConfig)
                        .build()
                )
                .setBufferSizeInBytes(bufferSize)
                .build()

            if (record.state != AudioRecord.STATE_INITIALIZED) {
                Log.e(TAG, "AudioRecord failed to initialize")
                record.release()
                return false
            }

            audioRecord = record
            currentFile = outputWavFile
            isRecording = true
            record.startRecording()

            recordingThread = thread(name = "InternalAudioCaptureThread") {
                val fos = FileOutputStream(outputWavFile)
                // Write placeholder 44-byte WAV header
                fos.write(ByteArray(44))
                var totalBytesRead = 0L
                val buffer = ByteArray(bufferSize)

                try {
                    while (isRecording) {
                        val read = record.read(buffer, 0, buffer.size)
                        if (read > 0) {
                            fos.write(buffer, 0, read)
                            totalBytesRead += read
                        }
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "Error writing audio PCM buffer", e)
                } finally {
                    runCatching { fos.flush() }
                    runCatching { fos.close() }
                    // Update header with true PCM size
                    writeWavHeader(outputWavFile, totalBytesRead)
                    Log.i(TAG, "Internal audio capture completed: ${outputWavFile.length()} bytes, $totalBytesRead PCM bytes")
                }
            }
            return true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to start internal audio playback capture", e)
            return false
        }
    }

    fun stop(): File? {
        isRecording = false
        try {
            audioRecord?.stop()
        } catch (e: Exception) {
            Log.w(TAG, "AudioRecord stop exception: ${e.message}")
        }
        recordingThread?.join(1500)
        recordingThread = null
        try {
            audioRecord?.release()
        } catch (e: Exception) {
            Log.w(TAG, "AudioRecord release exception: ${e.message}")
        }
        audioRecord = null
        return currentFile?.takeIf { it.exists() && it.length() > 44 }
    }

    private fun writeWavHeader(file: File, pcmDataLength: Long) {
        if (!file.exists() || pcmDataLength <= 0) return
        try {
            val raf = RandomAccessFile(file, "rw")
            raf.seek(0)
            val byteRate = SAMPLE_RATE * CHANNELS * BITS_PER_SAMPLE / 8
            val blockAlign = CHANNELS * BITS_PER_SAMPLE / 8
            val totalDataLen = pcmDataLength + 36

            val header = ByteBuffer.allocate(44).apply {
                order(ByteOrder.LITTLE_ENDIAN)
                put('R'.code.toByte())
                put('I'.code.toByte())
                put('F'.code.toByte())
                put('F'.code.toByte())
                putInt(totalDataLen.toInt())
                put('W'.code.toByte())
                put('A'.code.toByte())
                put('V'.code.toByte())
                put('E'.code.toByte())
                put('f'.code.toByte())
                put('m'.code.toByte())
                put('t'.code.toByte())
                put(' '.code.toByte())
                putInt(16) // Subchunk1Size
                putShort(1) // AudioFormat (1 = PCM)
                putShort(CHANNELS.toShort())
                putInt(SAMPLE_RATE)
                putInt(byteRate)
                putShort(blockAlign.toShort())
                putShort(BITS_PER_SAMPLE.toShort())
                put('d'.code.toByte())
                put('a'.code.toByte())
                put('t'.code.toByte())
                put('a'.code.toByte())
                putInt(pcmDataLength.toInt())
            }
            raf.write(header.array())
            raf.close()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to write WAV header", e)
        }
    }
}
