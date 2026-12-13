"""End-to-end orchestration for separating stems and generating sheet music."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from stemscribe.engraver import (
    estimate_key_signature,
    export_full_score_musicxml,
    export_musicxml_to_pdf,
    export_stem_musicxml,
)
from stemscribe.models import (
    INSTRUMENT_DEFAULTS,
    NoteEvent,
    PipelineResult,
    SeparationSettings,
    StemOutput,
    TranscriptionSettings,
)
from stemscribe.separator import SeparationCancelled, separate_stems
from stemscribe.transcriber import (
    transcribe_drums_experimental,
    transcribe_pitched_stem,
    write_multi_stem_midi,
)

ProgressCallback = Callable[[float, str], None]


def run_full_pipeline(
    input_audio: Path,
    output_dir: Path,
    sep_settings: SeparationSettings,
    custom_settings: TranscriptionSettings | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> PipelineResult:
    """Separate an audio track into stems, transcribe MIDI, and engrave MusicXML/PDF."""
    input_audio = Path(input_audio)
    output_dir = Path(output_dir)
    stems_dir = output_dir / "stems"
    midi_dir = output_dir / "midi"
    scores_dir = output_dir / "scores"

    def _sep_cb(frac: float, msg: str) -> None:
        if progress_cb:
            progress_cb(frac * 0.62, msg)

    stem_paths, bpm = separate_stems(
        audio_path=input_audio,
        stems_dir=stems_dir,
        settings=sep_settings,
        progress_cb=_sep_cb,
        cancel_event=cancel_event,
    )

    return transcribe_existing_stems(
        input_audio=input_audio,
        output_dir=output_dir,
        stem_paths=stem_paths,
        bpm=bpm,
        sep_settings=sep_settings,
        custom_settings=custom_settings,
        progress_cb=progress_cb,
        progress_offset=0.62,
        cancel_event=cancel_event,
    )


def transcribe_existing_stems(
    input_audio: Path,
    output_dir: Path,
    stem_paths: dict[str, Path],
    bpm: float,
    sep_settings: SeparationSettings,
    custom_settings: TranscriptionSettings | None = None,
    progress_cb: ProgressCallback | None = None,
    progress_offset: float = 0.0,
    cancel_event: threading.Event | None = None,
) -> PipelineResult:
    """Run (or re-run) transcription & engraving on already-separated stem WAV files."""
    midi_dir = output_dir / "midi"
    scores_dir = output_dir / "scores"
    song_title = input_audio.stem

    # Determine which stems to transcribe
    targets: list[str] = []
    for name in stem_paths:
        if sep_settings.selected_stems and name not in sep_settings.selected_stems:
            continue
        if name == "drums" and not sep_settings.transcribe_drums:
            continue
        # If merge_guitar_other is on, skip redundant separate "other" unless requested
        if (
            sep_settings.merge_guitar_other
            and "guitar+other" in stem_paths
            and name in ("guitar", "other")
            and not sep_settings.selected_stems
        ):
            continue
        targets.append(name)

    stems_notes: dict[str, list[NoteEvent]] = {}
    stem_outputs: dict[str, StemOutput] = {
        name: StemOutput(name=name, wav_path=path) for name, path in stem_paths.items()
    }

    total_steps = max(1, len(targets) + 2)
    span = 1.0 - progress_offset

    for idx, stem_name in enumerate(targets):
        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Cancelled during transcription.")

        if progress_cb:
            frac = progress_offset + span * (idx / total_steps)
            progress_cb(frac, f"Transcribing {stem_name} to MIDI...")

        wav_path = stem_paths[stem_name]
        midi_out = midi_dir / f"{stem_name}.mid"

        if stem_name == "drums":
            q_grid = custom_settings.quantize_grid if custom_settings else "1/16"
            notes = transcribe_drums_experimental(
                wav_path=wav_path,
                midi_out_path=midi_out,
                bpm=bpm,
                quantize_grid=q_grid,
            )
        else:
            tx_cfg = custom_settings or INSTRUMENT_DEFAULTS.get(
                stem_name, TranscriptionSettings()
            )
            notes = transcribe_pitched_stem(
                wav_path=wav_path,
                midi_out_path=midi_out,
                stem_name=stem_name,
                bpm=bpm,
                settings=tx_cfg,
            )

        stems_notes[stem_name] = notes
        stem_outputs[stem_name].midi_path = midi_out
        stem_outputs[stem_name].note_count = len(notes)

    if cancel_event and cancel_event.is_set():
        raise SeparationCancelled("Cancelled before sheet music engraving.")

    if progress_cb:
        progress_cb(progress_offset + span * ((len(targets) + 0.5) / total_steps), "Engraving sheet music (MusicXML & PDF)...")

    key_obj = estimate_key_signature(stems_notes)
    key_label = f"{key_obj.tonic.name} {key_obj.mode}"

    for stem_name, notes in stems_notes.items():
        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Cancelled during engraving.")
        xml_path = scores_dir / f"{stem_name}.musicxml"
        pdf_path = scores_dir / f"{stem_name}.pdf"
        export_stem_musicxml(
            stem_name=stem_name,
            events=notes,
            xml_out_path=xml_path,
            bpm=bpm,
            key_obj=key_obj,
            title=song_title,
        )
        export_musicxml_to_pdf(xml_path, pdf_path)
        stem_outputs[stem_name].musicxml_path = xml_path
        stem_outputs[stem_name].pdf_path = pdf_path

    full_midi = write_multi_stem_midi(
        stems_notes, midi_dir / "full_score.mid", bpm=bpm
    )
    full_xml = export_full_score_musicxml(
        stems_notes,
        scores_dir / "full_score.musicxml",
        bpm=bpm,
        key_obj=key_obj,
        title=song_title,
    )
    full_pdf = export_musicxml_to_pdf(full_xml, scores_dir / "full_score.pdf")

    if progress_cb:
        progress_cb(1.0, f"Done! Key: {key_label}, Tempo: {bpm:.0f} BPM")

    return PipelineResult(
        input_audio=input_audio,
        output_dir=output_dir,
        bpm=bpm,
        key_signature=key_label,
        stems=stem_outputs,
        full_midi_path=full_midi,
        full_musicxml_path=full_xml,
        full_pdf_path=full_pdf,
    )
