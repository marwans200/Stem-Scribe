package com.marwans200.stemscribe.audio

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

data class DecodedAudio(
    val left: FloatArray,
    val right: FloatArray,
    val sampleRate: Int,
) {
    fun toMono(): FloatArray {
        val mono = FloatArray(left.size)
        for (i in left.indices) {
            mono[i] = 0.5f * (left[i] + right[i])
        }
        return mono
    }
}

object AudioDecoder {

    fun decodeUri(context: Context, uri: Uri): DecodedAudio {
        val extractor = MediaExtractor()
        context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { afd ->
            extractor.setDataSource(afd.fileDescriptor, afd.startOffset, afd.length)
        } ?: error("Cannot open audio URI: $uri")

        try {
            var trackIndex = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                val mime = f.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    trackIndex = i
                    format = f
                    break
                }
            }
            require(trackIndex >= 0 && format != null) { "No audio track found in selected file." }
            extractor.selectTrack(trackIndex)

            val mime = format.getString(MediaFormat.KEY_MIME)!!
            var sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)

            val codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()

            val pcmOut = ByteArrayOutputStream()
            val info = MediaCodec.BufferInfo()
            var sawInputEOS = false
            var sawOutputEOS = false

            while (!sawOutputEOS) {
                if (!sawInputEOS) {
                    val inIdx = codec.dequeueInputBuffer(10_000)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)!!
                        val sampleSize = extractor.readSampleData(inBuf, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            sawInputEOS = true
                        } else {
                            codec.queueInputBuffer(inIdx, 0, sampleSize, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(info, 10_000)
                when {
                    outIdx >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outIdx)!!
                        if (info.size > 0) {
                            val chunk = ByteArray(info.size)
                            outBuf.position(info.offset)
                            outBuf.get(chunk)
                            pcmOut.write(chunk)
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            sawOutputEOS = true
                        }
                    }
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val newFmt = codec.outputFormat
                        if (newFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                            sampleRate = newFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        }
                        if (newFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                            channels = newFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                        }
                    }
                }
            }

            codec.stop()
            codec.release()

            val rawBytes = pcmOut.toByteArray()
            val shortBuf = ByteBuffer.wrap(rawBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            val totalSamples = shortBuf.remaining()
            val ch = channels.coerceAtLeast(1)
            val frames = totalSamples / ch

            val left = FloatArray(frames)
            val right = FloatArray(frames)
            for (i in 0 until frames) {
                val base = i * ch
                val l = shortBuf.get(base) / 32768.0f
                val r = if (ch > 1) shortBuf.get(base + 1) / 32768.0f else l
                left[i] = l
                right[i] = r
            }
            return DecodedAudio(left, right, sampleRate)
        } finally {
            extractor.release()
        }
    }

    fun resampleMono(input: FloatArray, srcRate: Int, dstRate: Int): FloatArray {
        if (srcRate == dstRate || input.isEmpty()) return input
        val outLen = ((input.size.toDouble() * dstRate) / srcRate).roundToInt().coerceAtLeast(1)
        val out = FloatArray(outLen)
        val ratio = (input.size - 1).toDouble() / (outLen - 1).coerceAtLeast(1)
        for (i in 0 until outLen) {
            val pos = i * ratio
            val idx = pos.toInt().coerceIn(0, input.lastIndex)
            val next = (idx + 1).coerceAtMost(input.lastIndex)
            val frac = (pos - idx).toFloat()
            out[i] = input[idx] * (1f - frac) + input[next] * frac
        }
        return out
    }

    fun writeStereoWav(file: File, left: FloatArray, right: FloatArray, sampleRate: Int) {
        file.parentFile?.mkdirs()
        val frames = minOf(left.size, right.size)
        val dataSize = frames * 4 // 2 channels * 16-bit
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + dataSize)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1) // PCM
        header.putShort(2) // stereo
        header.putInt(sampleRate)
        header.putInt(sampleRate * 4)
        header.putShort(4)
        header.putShort(16)
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(dataSize)

        FileOutputStream(file).use { fos ->
            fos.write(header.array())
            val buf = ByteBuffer.allocate(16384).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until frames) {
                if (buf.remaining() < 4) {
                    fos.write(buf.array(), 0, buf.position())
                    buf.clear()
                }
                val l = (left[i].coerceIn(-1f, 1f) * 32767f).roundToInt().toShort()
                val r = (right[i].coerceIn(-1f, 1f) * 32767f).roundToInt().toShort()
                buf.putShort(l)
                buf.putShort(r)
            }
            if (buf.position() > 0) {
                fos.write(buf.array(), 0, buf.position())
            }
        }
    }
}
