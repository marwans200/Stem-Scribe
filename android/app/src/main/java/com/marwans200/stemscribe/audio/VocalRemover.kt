package com.marwans200.stemscribe.audio

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

data class SeparatedVocalsResult(
    val vocalsLeft: FloatArray,
    val vocalsRight: FloatArray,
    val instLeft: FloatArray,
    val instRight: FloatArray,
)

/**
 * On-device DSP vocal remover using STFT spectral center-channel masking.
 * Isolates center-panned vocal energy (170 Hz - 4800 Hz) while preserving
 * low-end bass (<170 Hz) and stereo accompaniment.
 */
object VocalRemover {

    private const val FFT_SIZE = 2048
    private const val HOP_SIZE = 512

    fun separate(
        audio: DecodedAudio,
        onProgress: (Float) -> Unit = {},
    ): SeparatedVocalsResult {
        val n = minOf(audio.left.size, audio.right.size)
        val vL = FloatArray(n)
        val vR = FloatArray(n)
        val iL = FloatArray(n)
        val iR = FloatArray(n)

        val window = FloatArray(FFT_SIZE) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / FFT_SIZE))).toFloat()
        }
        val normAcc = FloatArray(n)

        val minBin = ((170.0 * FFT_SIZE) / audio.sampleRate).toInt().coerceIn(1, FFT_SIZE / 2)
        val maxBin = ((4800.0 * FFT_SIZE) / audio.sampleRate).toInt().coerceIn(minBin + 1, FFT_SIZE / 2)

        val reL = FloatArray(FFT_SIZE)
        val imL = FloatArray(FFT_SIZE)
        val reR = FloatArray(FFT_SIZE)
        val imR = FloatArray(FFT_SIZE)
        val vReL = FloatArray(FFT_SIZE)
        val vImL = FloatArray(FFT_SIZE)
        val vReR = FloatArray(FFT_SIZE)
        val vImR = FloatArray(FFT_SIZE)

        val totalFrames = ((n - FFT_SIZE).coerceAtLeast(0) / HOP_SIZE) + 1
        var frameIdx = 0
        var offset = 0
        while (offset < n) {
            for (k in 0 until FFT_SIZE) {
                val idx = offset + k
                val w = window[k]
                reL[k] = if (idx < n) audio.left[idx] * w else 0f
                imL[k] = 0f
                reR[k] = if (idx < n) audio.right[idx] * w else 0f
                imR[k] = 0f
            }

            fft(reL, imL, inverse = false)
            fft(reR, imR, inverse = false)

            for (k in 0 until FFT_SIZE) {
                val bin = if (k <= FFT_SIZE / 2) k else FFT_SIZE - k
                if (bin in minBin..maxBin) {
                    val midRe = 0.5f * (reL[k] + reR[k])
                    val midIm = 0.5f * (imL[k] + imR[k])
                    val sideRe = 0.5f * (reL[k] - reR[k])
                    val sideIm = 0.5f * (imL[k] - imR[k])

                    val midMag = hypot(midRe, midIm)
                    val sideMag = hypot(sideRe, sideIm)
                    val ratio = (midMag / (midMag + sideMag + 1e-6f))
                    // Soft mask: center-dominant energy goes to vocals
                    val vocalMask = ((ratio - 0.45f) * 2.2f).coerceIn(0f, 1f)

                    vReL[k] = midRe * vocalMask
                    vImL[k] = midIm * vocalMask
                    vReR[k] = midRe * vocalMask
                    vImR[k] = midIm * vocalMask

                    reL[k] -= vReL[k]
                    imL[k] -= vImL[k]
                    reR[k] -= vReR[k]
                    imR[k] -= vImR[k]
                } else {
                    vReL[k] = 0f
                    vImL[k] = 0f
                    vReR[k] = 0f
                    vImR[k] = 0f
                }
            }

            fft(vReL, vImL, inverse = true)
            fft(vReR, vImR, inverse = true)
            fft(reL, imL, inverse = true)
            fft(reR, imR, inverse = true)

            for (k in 0 until FFT_SIZE) {
                val idx = offset + k
                if (idx >= n) break
                val w = window[k]
                vL[idx] += vReL[k] * w
                vR[idx] += vReR[k] * w
                iL[idx] += reL[k] * w
                iR[idx] += reR[k] * w
                normAcc[idx] += w * w
            }

            frameIdx++
            if (frameIdx % 40 == 0) {
                onProgress((frameIdx.toFloat() / totalFrames.coerceAtLeast(1)).coerceIn(0f, 1f))
            }
            offset += HOP_SIZE
        }

        for (i in 0 until n) {
            val denom = normAcc[i].coerceAtLeast(1e-4f)
            vL[i] = (vL[i] / denom).coerceIn(-1f, 1f)
            vR[i] = (vR[i] / denom).coerceIn(-1f, 1f)
            iL[i] = (iL[i] / denom).coerceIn(-1f, 1f)
            iR[i] = (iR[i] / denom).coerceIn(-1f, 1f)
        }
        onProgress(1f)
        return SeparatedVocalsResult(vL, vR, iL, iR)
    }

    private fun fft(re: FloatArray, im: FloatArray, inverse: Boolean) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }

        var len = 2
        val sign = if (inverse) 1.0 else -1.0
        while (len <= n) {
            val ang = sign * 2.0 * PI / len
            val wLenRe = cos(ang).toFloat()
            val wLenIm = sin(ang).toFloat()
            var i = 0
            while (i < n) {
                var wRe = 1f
                var wIm = 0f
                for (k in 0 until len / 2) {
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + len / 2] * wRe - im[i + k + len / 2] * wIm
                    val vIm = re[i + k + len / 2] * wIm + im[i + k + len / 2] * wRe
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + len / 2] = uRe - vRe
                    im[i + k + len / 2] = uIm - vIm
                    val nextWRe = wRe * wLenRe - wIm * wLenIm
                    wIm = wRe * wLenIm + wIm * wLenRe
                    wRe = nextWRe
                }
                i += len
            }
            len = len shl 1
        }

        if (inverse) {
            val invN = 1f / n
            for (i in 0 until n) {
                re[i] *= invN
                im[i] *= invN
            }
        }
    }
}
