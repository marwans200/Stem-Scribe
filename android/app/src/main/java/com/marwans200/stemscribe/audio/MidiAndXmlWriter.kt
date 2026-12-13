package com.marwans200.stemscribe.audio

import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.math.roundToInt

object MidiAndXmlWriter {

    private const val TICKS_PER_BEAT = 480

    fun writeMidi(file: File, events: List<NoteEvent>, bpm: Float = 120f) {
        file.parentFile?.mkdirs()
        val track = ByteArrayOutputStream()
        // Tempo meta event (FF 51 03 tt tt tt)
        val usPerBeat = (60_000_000.0 / bpm).roundToInt()
        track.write(0x00)
        track.write(byteArrayOf(0xFF.toByte(), 0x51, 0x03))
        track.write((usPerBeat shr 16) and 0xFF)
        track.write((usPerBeat shr 8) and 0xFF)
        track.write(usPerBeat and 0xFF)

        data class MidiMsg(val tick: Int, val status: Int, val data1: Int, val data2: Int)

        val msgs = mutableListOf<MidiMsg>()
        val ticksPerSec = TICKS_PER_BEAT * (bpm / 60f)
        for (ev in events) {
            val tOn = (ev.startSec * ticksPerSec).roundToInt().coerceAtLeast(0)
            val tOff = (ev.endSec * ticksPerSec).roundToInt().coerceAtLeast(tOn + 20)
            msgs.add(MidiMsg(tOn, 0x90, ev.pitch.coerceIn(0, 127), ev.velocity.coerceIn(1, 127)))
            msgs.add(MidiMsg(tOff, 0x80, ev.pitch.coerceIn(0, 127), 0))
        }
        msgs.sortWith(compareBy<MidiMsg> { it.tick }.thenBy { it.status })

        var lastTick = 0
        for (m in msgs) {
            val delta = (m.tick - lastTick).coerceAtLeast(0)
            lastTick = m.tick
            writeVarLen(track, delta)
            track.write(m.status)
            track.write(m.data1)
            track.write(m.data2)
        }
        // End of track
        track.write(0x00)
        track.write(byteArrayOf(0xFF.toByte(), 0x2F, 0x00))

        val trkBytes = track.toByteArray()
        val out = ByteArrayOutputStream()
        out.write("MThd".toByteArray(Charsets.US_ASCII))
        writeIntBE(out, 6)
        writeShortBE(out, 0) // format 0
        writeShortBE(out, 1) // 1 track
        writeShortBE(out, TICKS_PER_BEAT)
        out.write("MTrk".toByteArray(Charsets.US_ASCII))
        writeIntBE(out, trkBytes.size)
        out.write(trkBytes)
        file.writeBytes(out.toByteArray())
    }

    fun writeMusicXml(file: File, title: String, events: List<NoteEvent>, bpm: Float = 120f) {
        file.parentFile?.mkdirs()
        val sb = StringBuilder()
        sb.appendLine("""<?xml version="1.0" encoding="UTF-8"?>""")
        sb.appendLine("""<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">""")
        sb.appendLine("""<score-partwise version="3.1">""")
        sb.appendLine("""  <work><work-title>${escapeXml(title)}</work-title></work>""")
        sb.appendLine("""  <part-list><score-part id="P1"><part-name>Transcribed Stem</part-name></score-part></part-list>""")
        sb.appendLine("""  <part id="P1">""")
        sb.appendLine("""    <measure number="1">""")
        sb.appendLine("""      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>""")
        sb.appendLine("""      <sound tempo="${bpm.roundToInt()}"/>""")

        val stepNames = arrayOf("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
        val alters = intArrayOf(0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0)

        var measureNum = 1
        var measureBeats = 0
        for (ev in events.take(600)) {
            val durSixteenths = ((ev.endSec - ev.startSec) * (bpm / 60f) * 4f).roundToInt().coerceIn(1, 16)
            if (measureBeats + durSixteenths > 16) {
                sb.appendLine("""    </measure>""")
                measureNum++
                measureBeats = 0
                sb.appendLine("""    <measure number="$measureNum">""")
            }
            measureBeats += durSixteenths
            val pc = ((ev.pitch % 12) + 12) % 12
            val oct = (ev.pitch / 12) - 1
            sb.appendLine("""      <note><pitch><step>${stepNames[pc]}</step><alter>${alters[pc]}</alter><octave>$oct</octave></pitch><duration>$durSixteenths</duration></note>""")
        }
        if (events.isEmpty()) {
            sb.appendLine("""      <note><rest/><duration>16</duration></note>""")
        }
        sb.appendLine("""    </measure>""")
        sb.appendLine("""  </part>""")
        sb.appendLine("""</score-partwise>""")
        file.writeText(sb.toString(), Charsets.UTF_8)
    }

    private fun escapeXml(s: String): String =
        s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    private fun writeVarLen(out: ByteArrayOutputStream, value: Int) {
        var v = value
        var buf = v and 0x7F
        while ((v shr 7) > 0) {
            v = v shr 7
            buf = (buf shl 8) or ((v and 0x7F) or 0x80)
        }
        while (true) {
            out.write(buf and 0xFF)
            if ((buf and 0x80) != 0) buf = buf shr 8 else break
        }
    }

    private fun writeIntBE(out: ByteArrayOutputStream, v: Int) {
        out.write((v shr 24) and 0xFF)
        out.write((v shr 16) and 0xFF)
        out.write((v shr 8) and 0xFF)
        out.write(v and 0xFF)
    }

    private fun writeShortBE(out: ByteArrayOutputStream, v: Int) {
        out.write((v shr 8) and 0xFF)
        out.write(v and 0xFF)
    }
}
