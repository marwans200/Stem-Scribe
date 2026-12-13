"""Sheet music engraving via music21 (MusicXML), Verovio (SVG), and Qt (PDF)."""

from __future__ import annotations

import re
from pathlib import Path

import music21
import verovio
from PySide6 import QtCore, QtGui, QtSvg

from stemscribe.models import NoteEvent

_VEROVIO_TOOLKIT: verovio.toolkit | None = None
_INNER_SVG_RE = re.compile(r'<svg class="definition-scale"[^>]*viewBox="([^"]+)"[^>]*>')

_CLEF_MAP = {
    "vocals": music21.clef.TrebleClef,
    "guitar": music21.clef.Treble8vbClef,
    "guitar+other": music21.clef.Treble8vbClef,
    "bass": music21.clef.BassClef,
    "piano": music21.clef.TrebleClef,
    "other": music21.clef.TrebleClef,
    "drums": music21.clef.PercussionClef,
}

_DISPLAY_NAMES = {
    "vocals": "Vocals",
    "guitar": "Guitar",
    "guitar+other": "Guitar + Other",
    "bass": "Bass",
    "piano": "Piano",
    "other": "Other",
    "drums": "Drums (Experimental)",
}


def _get_verovio() -> verovio.toolkit:
    global _VEROVIO_TOOLKIT
    if _VEROVIO_TOOLKIT is None:
        _VEROVIO_TOOLKIT = verovio.toolkit()
    return _VEROVIO_TOOLKIT


def _snap_quarter_length(ql: float) -> float:
    """Snap duration in quarter notes to MusicXML-friendly note lengths."""
    if ql <= 0.1875:
        return 0.125  # 32nd
    # Snap to nearest 16th-note or triplet-friendly multiple
    snapped = round(ql * 4.0) / 4.0
    return max(0.25, snapped)


def build_part_from_events(
    stem_name: str,
    events: list[NoteEvent],
    bpm: float,
    key_obj: music21.key.Key | None = None,
) -> music21.stream.Part:
    """Construct a clean, quantized music21 Part from NoteEvents."""
    part = music21.stream.Part()
    part.id = stem_name
    part.partName = _DISPLAY_NAMES.get(stem_name, stem_name.title())

    clef_cls = _CLEF_MAP.get(stem_name, music21.clef.TrebleClef)
    part.append(clef_cls())
    part.append(music21.meter.TimeSignature("4/4"))
    part.append(music21.tempo.MetronomeMark(number=round(bpm)))
    if key_obj is not None and stem_name != "drums":
        part.append(music21.key.Key(key_obj.tonic, key_obj.mode))

    if not events:
        part.append(music21.note.Rest(quarterLength=4.0))
        return part.makeMeasures(inPlace=False)

    sec_per_beat = 60.0 / max(20.0, bpm)

    # Group simultaneous notes (within 1/32nd beat) into Chords for cleaner notation
    buckets: dict[int, list[NoteEvent]] = {}
    for ev in events:
        start_beats = max(0.0, ev.start / sec_per_beat)
        tick = round(start_beats * 4.0)  # 16th-note grid tick
        buckets.setdefault(tick, []).append(ev)

    cursor_beats = 0.0
    prev_elem: music21.note.NotRest | None = None
    prev_onset: float = 0.0
    for tick in sorted(buckets.keys()):
        onset_beats = tick / 4.0
        if prev_elem is not None and onset_beats < cursor_beats:
            trimmed = _snap_quarter_length(max(0.25, onset_beats - prev_onset))
            prev_elem.quarterLength = min(prev_elem.quarterLength, trimmed)
            cursor_beats = prev_onset + prev_elem.quarterLength

        if onset_beats > cursor_beats + 0.125:
            rest_len = _snap_quarter_length(onset_beats - cursor_beats)
            part.insert(cursor_beats, music21.note.Rest(quarterLength=rest_len))
            cursor_beats = onset_beats
        elif onset_beats < cursor_beats:
            onset_beats = cursor_beats

        group = buckets[tick]
        dur_beats = max((g.end - g.start) / sec_per_beat for g in group)
        ql = _snap_quarter_length(min(dur_beats, 4.0))

        # Deduplicate pitches inside the same chord
        pitches = sorted({g.pitch for g in group})
        if stem_name == "drums":
            # Map GM drum pitches onto readable staff positions (kick=F4, snare=C5, hat=G5)
            drum_staff_map = {36: 65, 38: 72, 42: 79}
            mapped = [drum_staff_map.get(p, 72) for p in pitches]
            elem: music21.note.NotRest
            if len(mapped) == 1:
                elem = music21.note.Unpitched()
                elem.displayStep = music21.pitch.Pitch(mapped[0]).step
                elem.displayOctave = music21.pitch.Pitch(mapped[0]).octave
                elem.quarterLength = ql
            else:
                elem = music21.chord.Chord(mapped, quarterLength=ql)
            part.insert(onset_beats, elem)
        else:
            if len(pitches) == 1:
                elem = music21.note.Note(pitches[0], quarterLength=ql)
            else:
                elem = music21.chord.Chord(pitches[:4], quarterLength=ql)
            part.insert(onset_beats, elem)

        prev_elem = elem
        prev_onset = onset_beats
        cursor_beats = onset_beats + ql

    try:
        measured = part.makeMeasures(inPlace=False)
        measured.makeTies(inPlace=True)
        return measured
    except Exception:
        return part


def estimate_key_signature(stems_notes: dict[str, list[NoteEvent]]) -> music21.key.Key:
    """Estimate overall song key from pitched note events."""
    temp_stream = music21.stream.Stream()
    for name, events in stems_notes.items():
        if name == "drums":
            continue
        for ev in events[:400]:
            temp_stream.append(music21.note.Note(ev.pitch, quarterLength=0.5))

    if len(temp_stream.notes) < 4:
        return music21.key.Key("C")

    try:
        analyzed = temp_stream.analyze("key")
        if isinstance(analyzed, music21.key.Key):
            return analyzed
    except Exception:
        pass
    return music21.key.Key("C")


def export_stem_musicxml(
    stem_name: str,
    events: list[NoteEvent],
    xml_out_path: Path,
    bpm: float,
    key_obj: music21.key.Key,
    title: str = "",
) -> Path:
    """Write a single stem score to MusicXML."""
    xml_out_path = Path(xml_out_path)
    xml_out_path.parent.mkdir(parents=True, exist_ok=True)

    score = music21.stream.Score()
    md = music21.metadata.Metadata()
    label = _DISPLAY_NAMES.get(stem_name, stem_name.title())
    md.title = f"{title} — {label}" if title else label
    md.composer = "Transcribed locally by StemScribe"
    score.metadata = md

    part = build_part_from_events(stem_name, events, bpm=bpm, key_obj=key_obj)
    score.append(part)
    score.write("musicxml", fp=str(xml_out_path))
    return xml_out_path


def export_full_score_musicxml(
    stems_notes: dict[str, list[NoteEvent]],
    xml_out_path: Path,
    bpm: float,
    key_obj: music21.key.Key,
    title: str = "",
) -> Path:
    """Combine all transcribed stems into one multi-part MusicXML score."""
    xml_out_path = Path(xml_out_path)
    xml_out_path.parent.mkdir(parents=True, exist_ok=True)

    score = music21.stream.Score()
    md = music21.metadata.Metadata()
    md.title = title or "Full Band Score"
    md.composer = "Transcribed locally by StemScribe"
    score.metadata = md

    preferred_order = ["vocals", "guitar", "guitar+other", "piano", "other", "bass", "drums"]
    ordered_names = [n for n in preferred_order if n in stems_notes] + [
        n for n in stems_notes if n not in preferred_order
    ]

    for name in ordered_names:
        events = stems_notes[name]
        if not events:
            continue
        score.append(build_part_from_events(name, events, bpm=bpm, key_obj=key_obj))

    if not score.parts:
        score.append(build_part_from_events("other", [], bpm=bpm, key_obj=key_obj))

    score.write("musicxml", fp=str(xml_out_path))
    return xml_out_path


def _normalize_svg_for_qt(svg: str) -> str:
    """Flatten Verovio's nested <svg class='definition-scale'> so QtSvg renders it."""
    m_vb = _INNER_SVG_RE.search(svg)
    if m_vb:
        vb = m_vb.group(1)
        svg = re.sub(
            r'<svg (width="[^"]+" height="[^"]+")',
            rf'<svg \1 viewBox="{vb}" color="#000000" fill="#000000"',
            svg,
            count=1,
        )
        svg = svg.replace(m_vb.group(0), '<g stroke="#000000">', 1)
        last_close = svg.rfind("</svg>")
        inner_close = svg[:last_close].rfind("</svg>") if last_close != -1 else -1
        if inner_close != -1:
            svg = svg[:inner_close] + "</g>" + svg[inner_close + 6 :]
    return svg.replace("currentColor", "#000000")


def render_musicxml_to_svgs(xml_path: Path, scale: int = 42) -> list[str]:
    """Render all pages of a MusicXML file into Qt-compatible SVG strings via Verovio."""
    tk = _get_verovio()
    tk.setOptions(
        {
            "scale": scale,
            "pageWidth": 2100,
            "pageHeight": 2970,
            "adjustPageHeight": False,
            "footer": "none",
            "header": "auto",
            "breaks": "auto",
        }
    )
    tk.loadFile(str(xml_path))
    page_count = max(1, tk.getPageCount())
    return [_normalize_svg_for_qt(tk.renderToSVG(page_idx)) for page_idx in range(1, page_count + 1)]


def export_musicxml_to_pdf(xml_path: Path, pdf_out_path: Path) -> Path:
    """Render MusicXML pages through Verovio -> QSvgRenderer -> QPdfWriter."""
    pdf_out_path = Path(pdf_out_path)
    pdf_out_path.parent.mkdir(parents=True, exist_ok=True)

    svgs = render_musicxml_to_svgs(xml_path, scale=40)
    writer = QtGui.QPdfWriter(str(pdf_out_path))
    writer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.PageSizeId.A4))
    writer.setResolution(150)

    painter = QtGui.QPainter(writer)
    try:
        for idx, svg_str in enumerate(svgs):
            if idx > 0:
                writer.newPage()
            renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg_str.encode("utf-8")))
            if renderer.isValid():
                renderer.render(painter)
    finally:
        painter.end()

    return pdf_out_path
