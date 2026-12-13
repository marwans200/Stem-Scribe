"""Data structures and instrument presets for StemScribe."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TranscriptionSettings:
    """Controls audio-to-MIDI transcription and distortion cleanup."""

    onset_threshold: float = 0.50
    frame_threshold: float = 0.30
    min_note_length_ms: float = 100.0
    quantize_grid: str = "1/16"  # "Off", "1/16", "1/8", "1/8t", "1/4"
    monophonic: bool = False
    suppress_harmonics: bool = False
    min_midi: int = 24
    max_midi: int = 108


@dataclass(frozen=True)
class SeparationSettings:
    """Controls Demucs source separation."""

    model_name: str = "htdemucs_6s"  # "htdemucs_6s", "htdemucs", "htdemucs_ft"
    run_mode: str = "full"  # "full" | "vocal_remover" | "stems_only"
    merge_guitar_other: bool = False
    transcribe_drums: bool = False
    selected_stems: tuple[str, ...] = ()  # empty = transcribe all available stems


@dataclass
class NoteEvent:
    """Cleaned musical note event in seconds."""

    start: float
    end: float
    pitch: int
    velocity: int = 90
    confidence: float = 1.0


@dataclass
class StemOutput:
    """Artifacts generated for a single separated instrument stem."""

    name: str
    wav_path: Path
    midi_path: Path | None = None
    musicxml_path: Path | None = None
    pdf_path: Path | None = None
    note_count: int = 0


@dataclass
class PipelineResult:
    """Complete output from separating and transcribing a song."""

    input_audio: Path
    output_dir: Path
    bpm: float
    key_signature: str
    stems: dict[str, StemOutput] = field(default_factory=dict)
    full_midi_path: Path | None = None
    full_musicxml_path: Path | None = None
    full_pdf_path: Path | None = None


INSTRUMENT_DEFAULTS: dict[str, TranscriptionSettings] = {
    "vocals": TranscriptionSettings(
        onset_threshold=0.52,
        frame_threshold=0.35,
        min_note_length_ms=90.0,
        quantize_grid="1/16",
        monophonic=True,
        suppress_harmonics=False,
        min_midi=40,
        max_midi=88,
    ),
    "guitar": TranscriptionSettings(
        onset_threshold=0.58,
        frame_threshold=0.38,
        min_note_length_ms=85.0,
        quantize_grid="1/16",
        monophonic=False,
        suppress_harmonics=True,
        min_midi=38,  # D2 (drop D)
        max_midi=88,  # E6
    ),
    "guitar+other": TranscriptionSettings(
        onset_threshold=0.60,
        frame_threshold=0.40,
        min_note_length_ms=90.0,
        quantize_grid="1/16",
        monophonic=False,
        suppress_harmonics=True,
        min_midi=38,
        max_midi=91,
    ),
    "bass": TranscriptionSettings(
        onset_threshold=0.52,
        frame_threshold=0.35,
        min_note_length_ms=95.0,
        quantize_grid="1/16",
        monophonic=True,
        suppress_harmonics=True,
        min_midi=24,  # C1
        max_midi=67,  # G4
    ),
    "piano": TranscriptionSettings(
        onset_threshold=0.48,
        frame_threshold=0.28,
        min_note_length_ms=80.0,
        quantize_grid="1/16",
        monophonic=False,
        suppress_harmonics=False,
        min_midi=21,
        max_midi=108,
    ),
    "other": TranscriptionSettings(
        onset_threshold=0.52,
        frame_threshold=0.32,
        min_note_length_ms=90.0,
        quantize_grid="1/16",
        monophonic=False,
        suppress_harmonics=False,
        min_midi=36,
        max_midi=96,
    ),
}

PRESET_PROFILES: dict[str, TranscriptionSettings | None] = {
    "Auto (Per-Instrument Defaults)": None,
    "Distorted Guitar (Riff / Chords)": TranscriptionSettings(
        onset_threshold=0.64,
        frame_threshold=0.44,
        min_note_length_ms=95.0,
        quantize_grid="1/16",
        monophonic=False,
        suppress_harmonics=True,
        min_midi=38,
        max_midi=88,
    ),
    "Guitar Solo (Monophonic Lead)": TranscriptionSettings(
        onset_threshold=0.56,
        frame_threshold=0.38,
        min_note_length_ms=75.0,
        quantize_grid="1/16",
        monophonic=True,
        suppress_harmonics=True,
        min_midi=40,
        max_midi=91,
    ),
    "Clean / Acoustic": TranscriptionSettings(
        onset_threshold=0.45,
        frame_threshold=0.26,
        min_note_length_ms=70.0,
        quantize_grid="1/16",
        monophonic=False,
        suppress_harmonics=False,
        min_midi=28,
        max_midi=104,
    ),
    "Vocals / Lead Melody": TranscriptionSettings(
        onset_threshold=0.52,
        frame_threshold=0.34,
        min_note_length_ms=90.0,
        quantize_grid="1/16",
        monophonic=True,
        suppress_harmonics=False,
        min_midi=40,
        max_midi=88,
    ),
}
