package com.marwans200.stemscribe.audio

import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.OpenableColumns
import java.io.File

enum class AndroidRunMode {
    VOCAL_REMOVER_ONLY,
    VOCALS_AND_TRANSCRIPTION,
}

data class SavedProject(
    val name: String,
    val folder: File,
    val wavFiles: List<File>,
    val midiFiles: List<File>,
    val xmlFiles: List<File>,
    val noteCount: Int = 0,
)

object StemScribeEngine {

    fun getDocumentsRoot(context: Context): File {
        val publicDocs = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS)
        val preferred = File(publicDocs, "StemScribe")
        if (preferred.exists() || preferred.mkdirs()) {
            val probe = File(preferred, ".write_test")
            val writable = runCatching {
                probe.writeText("ok")
                probe.delete()
                true
            }.getOrDefault(false)
            if (writable) return preferred
        }
        val scoped = File(context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), "StemScribe")
        scoped.mkdirs()
        return scoped
    }

    fun resolveDisplayName(context: Context, uri: Uri): String {
        context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0 && cursor.moveToFirst()) {
                return cursor.getString(idx)
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "track"
    }

    fun processTrack(
        context: Context,
        uri: Uri,
        outputDir: File,
        mode: AndroidRunMode,
        monophonic: Boolean,
        suppressHarmonics: Boolean,
        onStatus: (Float, String) -> Unit,
    ): SavedProject {
        val trackTitle = resolveDisplayName(context, uri).substringBeforeLast('.')
        onStatus(0.05f, "Decoding $trackTitle...")
        val decoded = AudioDecoder.decodeUri(context, uri)

        onStatus(0.15f, "Separating vocals & instrumental...")
        val separated = VocalRemover.separate(decoded) { frac ->
            val scale = if (mode == AndroidRunMode.VOCAL_REMOVER_ONLY) 0.80f else 0.45f
            onStatus(0.15f + frac * scale, "Separating vocals (${(frac * 100).toInt()}%)...")
        }

        val stemsDir = File(outputDir, "stems")
        val vocalsWav = File(stemsDir, "vocals.wav")
        val instWav = File(stemsDir, "instrumental.wav")
        AudioDecoder.writeStereoWav(vocalsWav, separated.vocalsLeft, separated.vocalsRight, decoded.sampleRate)
        AudioDecoder.writeStereoWav(instWav, separated.instLeft, separated.instRight, decoded.sampleRate)

        val midiFiles = mutableListOf<File>()
        val xmlFiles = mutableListOf<File>()
        var totalNotes = 0

        if (mode == AndroidRunMode.VOCALS_AND_TRANSCRIPTION) {
            onStatus(0.65f, "Transcribing instrumental & vocals to MIDI (Basic Pitch ONNX)...")
            val transcriber = BasicPitchTranscriber(context)
            val instMono = FloatArray(separated.instLeft.size) { i ->
                0.5f * (separated.instLeft[i] + separated.instRight[i])
            }
            val notes = transcriber.transcribe(
                monoAudio = instMono,
                sampleRate = decoded.sampleRate,
                monophonic = monophonic,
                suppressHarmonics = suppressHarmonics,
            ) { frac ->
                onStatus(0.65f + frac * 0.30f, "Transcribing notes (${(frac * 100).toInt()}%)...")
            }
            totalNotes = notes.size

            val midiFile = File(outputDir, "midi/instrumental.mid")
            val xmlFile = File(outputDir, "scores/instrumental.musicxml")
            MidiAndXmlWriter.writeMidi(midiFile, notes)
            MidiAndXmlWriter.writeMusicXml(xmlFile, trackTitle, notes)
            midiFiles.add(midiFile)
            xmlFiles.add(xmlFile)
        }

        onStatus(1.0f, "Done! Saved in ${outputDir.name}")
        return SavedProject(
            name = outputDir.name,
            folder = outputDir,
            wavFiles = listOf(vocalsWav, instWav),
            midiFiles = midiFiles,
            xmlFiles = xmlFiles,
            noteCount = totalNotes,
        )
    }

    fun scanSavedProjects(context: Context): List<SavedProject> {
        val root = getDocumentsRoot(context)
        val results = mutableListOf<SavedProject>()

        fun inspectDir(dir: File, displayName: String) {
            val stemsDir = File(dir, "stems")
            val wavs = if (stemsDir.isDirectory) {
                stemsDir.listFiles { f -> f.extension.lowercase() == "wav" }?.sortedBy { it.name }.orEmpty()
            } else {
                emptyList()
            }
            if (wavs.isNotEmpty()) {
                val mids = File(dir, "midi").listFiles()?.filter { it.extension.lowercase() == "mid" }.orEmpty()
                val xmls = File(dir, "scores").listFiles()?.filter { it.extension.lowercase() == "musicxml" }.orEmpty()
                results.add(SavedProject(displayName, dir, wavs, mids, xmls))
            }
        }

        root.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name }?.forEach { top ->
            inspectDir(top, top.name)
            top.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name }?.forEach { sub ->
                inspectDir(sub, "${top.name} / ${sub.name}")
            }
        }
        return results
    }
}
