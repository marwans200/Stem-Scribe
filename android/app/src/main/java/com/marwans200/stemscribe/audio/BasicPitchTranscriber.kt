package com.marwans200.stemscribe.audio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import kotlin.math.roundToInt

data class NoteEvent(
    val startSec: Float,
    val endSec: Float,
    val pitch: Int,
    val velocity: Int,
    val confidence: Float,
)

/**
 * Runs Spotify's Basic Pitch (nmp.onnx) natively on Android via ONNX Runtime,
 * with distortion harmonic suppression and monophonic lead filtering.
 */
class BasicPitchTranscriber(context: Context) {

    companion object {
        private const val SAMPLE_RATE = 22050
        private const val WINDOW_SAMPLES = 43844
        private const val HOP_SAMPLES = WINDOW_SAMPLES - 3840
        private const val FRAMES_PER_WINDOW = 172
        private const val NUM_PITCHES = 88
        private const val MIDI_OFFSET = 21
        private const val FPS = 22050f / 256f
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val modelBytes = context.assets.open("nmp.onnx").use { it.readBytes() }
        session = env.createSession(modelBytes, OrtSession.SessionOptions())
    }

    fun transcribe(
        monoAudio: FloatArray,
        sampleRate: Int,
        onsetThreshold: Float = 0.55f,
        frameThreshold: Float = 0.35f,
        minNoteMs: Float = 85f,
        monophonic: Boolean = false,
        suppressHarmonics: Boolean = true,
        onProgress: (Float) -> Unit = {},
    ): List<NoteEvent> {
        val audio22k = AudioDecoder.resampleMono(monoAudio, sampleRate, SAMPLE_RATE)
        if (audio22k.isEmpty()) return emptyList()

        val rawNotes = mutableListOf<NoteEvent>()
        val totalWindows = ((audio22k.size + HOP_SAMPLES - 1) / HOP_SAMPLES).coerceAtLeast(1)

        val windowBuf = FloatArray(WINDOW_SAMPLES)
        var winIdx = 0
        var offset = 0
        while (offset < audio22k.size) {
            windowBuf.fill(0f)
            val copyLen = minOf(WINDOW_SAMPLES, audio22k.size - offset)
            System.arraycopy(audio22k, offset, windowBuf, 0, copyLen)

            val tensor = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(windowBuf),
                longArrayOf(1, WINDOW_SAMPLES.toLong(), 1),
            )
            val result = tensor.use {
                session.run(mapOf("serving_default_input_2:0" to it))
            }
            result.use { res ->
                @Suppress("UNCHECKED_CAST")
                val noteOut = (res.get("StatefulPartitionedCall:1").get().value as Array<Array<FloatArray>>)[0]
                @Suppress("UNCHECKED_CAST")
                val onsetOut = (res.get("StatefulPartitionedCall:2").get().value as Array<Array<FloatArray>>)[0]

                val winStartSec = offset.toFloat() / SAMPLE_RATE
                extractNotesFromWindow(
                    noteProbs = noteOut,
                    onsetProbs = onsetOut,
                    winStartSec = winStartSec,
                    onsetThreshold = onsetThreshold,
                    frameThreshold = frameThreshold,
                    minNoteSec = minNoteMs / 1000f,
                    out = rawNotes,
                )
            }

            winIdx++
            onProgress((winIdx.toFloat() / totalWindows).coerceIn(0f, 1f))
            offset += HOP_SAMPLES
        }

        return cleanEvents(rawNotes, monophonic = monophonic, suppressHarmonics = suppressHarmonics)
    }

    private fun extractNotesFromWindow(
        noteProbs: Array<FloatArray>,
        onsetProbs: Array<FloatArray>,
        winStartSec: Float,
        onsetThreshold: Float,
        frameThreshold: Float,
        minNoteSec: Float,
        out: MutableList<NoteEvent>,
    ) {
        val frames = minOf(noteProbs.size, FRAMES_PER_WINDOW)
        for (pIdx in 0 until NUM_PITCHES) {
            var activeStart = -1
            var peakConf = 0f
            for (f in 0 until frames) {
                val nProb = noteProbs[f][pIdx]
                val oProb = onsetProbs[f][pIdx]
                if (activeStart < 0) {
                    if (oProb >= onsetThreshold && nProb >= frameThreshold) {
                        activeStart = f
                        peakConf = maxOf(nProb, oProb)
                    }
                } else {
                    if (nProb >= frameThreshold) {
                        peakConf = maxOf(peakConf, nProb)
                    } else {
                        val sSec = winStartSec + activeStart / FPS
                        val eSec = winStartSec + f / FPS
                        if (eSec - sSec >= minNoteSec) {
                            out.add(
                                NoteEvent(
                                    startSec = sSec,
                                    endSec = eSec,
                                    pitch = MIDI_OFFSET + pIdx,
                                    velocity = (peakConf * 110f + 17f).roundToInt().coerceIn(24, 127),
                                    confidence = peakConf,
                                )
                            )
                        }
                        activeStart = -1
                        peakConf = 0f
                    }
                }
            }
            if (activeStart >= 0) {
                val sSec = winStartSec + activeStart / FPS
                val eSec = winStartSec + frames / FPS
                if (eSec - sSec >= minNoteSec) {
                    out.add(
                        NoteEvent(
                            startSec = sSec,
                            endSec = eSec,
                            pitch = MIDI_OFFSET + pIdx,
                            velocity = (peakConf * 110f + 17f).roundToInt().coerceIn(24, 127),
                            confidence = peakConf,
                        )
                    )
                }
            }
        }
    }

    private fun cleanEvents(
        events: List<NoteEvent>,
        monophonic: Boolean,
        suppressHarmonics: Boolean,
    ): List<NoteEvent> {
        var notes = events.sortedWith(compareBy<NoteEvent> { it.startSec }.thenByDescending { it.confidence })
        if (suppressHarmonics) {
            val intervals = setOf(12, 19, 24)
            val kept = mutableListOf<NoteEvent>()
            for (cand in notes) {
                val isGhost = kept.any { ex ->
                    cand.startSec in (ex.startSec - 0.06f)..ex.endSec &&
                        (cand.pitch - ex.pitch) in intervals &&
                        cand.confidence < ex.confidence * 0.92f
                }
                if (!isGhost) kept.add(cand)
            }
            notes = kept
        }
        if (monophonic && notes.isNotEmpty()) {
            val mono = mutableListOf<NoteEvent>()
            for (n in notes) {
                if (mono.isEmpty()) {
                    mono.add(n)
                    continue
                }
                val prev = mono.last()
                if (n.startSec < prev.endSec) {
                    if (n.startSec - prev.startSec < 0.045f) {
                        if (n.confidence > prev.confidence * 1.1f) mono[mono.lastIndex] = n
                        continue
                    }
                    mono[mono.lastIndex] = prev.copy(endSec = maxOf(prev.startSec + 0.04f, n.startSec))
                }
                mono.add(n)
            }
            notes = mono
        }
        return notes
    }
}
