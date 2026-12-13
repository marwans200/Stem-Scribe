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
            scale = 1.0 if sep_settings.run_mode in ("vocal_remover", "stems_only") else 0.62
            progress_cb(frac * scale, msg)

    stem_paths, bpm = separate_stems(
        audio_path=input_audio,
        stems_dir=stems_dir,
        settings=sep_settings,
        progress_cb=_sep_cb,
        cancel_event=cancel_event,
    )

    if sep_settings.run_mode in ("vocal_remover", "stems_only"):
        stem_outputs = {
            name: StemOutput(name=name, wav_path=path) for name, path in stem_paths.items()
        }
        if progress_cb:
            mode_label = (
                "Vocal remover complete (vocals + instrumental saved)."
                if sep_settings.run_mode == "vocal_remover"
                else f"Separated {len(stem_outputs)} audio stems."
            )
            progress_cb(1.0, mode_label)
        return PipelineResult(
            input_audio=input_audio,
            output_dir=output_dir,
            bpm=bpm,
            key_signature="Audio Only",
            stems=stem_outputs,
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


def load_existing_output(output_dir: Path) -> PipelineResult:
    """Load an existing StemScribe output folder (or folder of WAV/audio files) for playback & re-transcription."""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        raise FileNotFoundError(f"Output folder not found: {output_dir}")

    stems_dir = output_dir / "stems"
    if not stems_dir.is_dir():
        stems_dir = output_dir

    midi_dir = output_dir / "midi"
    scores_dir = output_dir / "scores"

    audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    audio_files = sorted(
        p for p in stems_dir.iterdir() if p.is_file() and p.suffix.lower() in audio_exts
    )
    if not audio_files:
        raise FileNotFoundError(f"No audio stems found in {stems_dir}")

    stems: dict[str, StemOutput] = {}
    for wav_path in audio_files:
        name = wav_path.stem
        midi_path = midi_dir / f"{name}.mid"
        xml_path = scores_dir / f"{name}.musicxml"
        pdf_path = scores_dir / f"{name}.pdf"

        note_count = 0
        if midi_path.is_file():
            try:
                import pretty_midi

                pm = pretty_midi.PrettyMIDI(str(midi_path))
                note_count = sum(len(inst.notes) for inst in pm.instruments)
            except Exception:
                note_count = 0

        stems[name] = StemOutput(
            name=name,
            wav_path=wav_path,
            midi_path=midi_path if midi_path.is_file() else None,
            musicxml_path=xml_path if xml_path.is_file() else None,
            pdf_path=pdf_path if pdf_path.is_file() else None,
            note_count=note_count,
        )

    full_midi = midi_dir / "full_score.mid"
    full_xml = scores_dir / "full_score.musicxml"
    full_pdf = scores_dir / "full_score.pdf"

    return PipelineResult(
        input_audio=audio_files[0],
        output_dir=output_dir,
        bpm=120.0,
        key_signature="Loaded Output",
        stems=stems,
        full_midi_path=full_midi if full_midi.is_file() else None,
        full_musicxml_path=full_xml if full_xml.is_file() else None,
        full_pdf_path=full_pdf if full_pdf.is_file() else None,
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
