"""Audio-to-MIDI transcription with Basic Pitch ONNX and distortion cleanup."""

from __future__ import annotations

from pathlib import Path

import basic_pitch
import librosa
import numpy as np
import pretty_midi
from basic_pitch.inference import Model, predict

from stemscribe.models import NoteEvent, TranscriptionSettings

_BP_MODEL: Model | None = None

_GRID_DIVISIONS: dict[str, float] = {
    "Off": 0.0,
    "1/16": 0.25,
    "1/8": 0.5,
    "1/8t": 1.0 / 3.0,
    "1/4": 1.0,
}

INSTRUMENT_MIDI_PROGRAMS: dict[str, tuple[int, bool]] = {
    "vocals": (52, False),       # Choir Aahs / Voice
    "guitar": (29, False),       # Overdriven Guitar
    "guitar+other": (30, False), # Distortion Guitar
    "bass": (33, False),         # Electric Bass (finger)
    "piano": (0, False),         # Acoustic Grand Piano
    "other": (26, False),        # Clean Electric Guitar / Pad
    "drums": (0, True),          # Drum kit
}


def _get_bp_model() -> Model:
    global _BP_MODEL
    if _BP_MODEL is None:
        _BP_MODEL = Model(basic_pitch.ICASSP_2022_MODEL_PATH)
    return _BP_MODEL


def _midi_to_hz(midi_note: int) -> float:
    return float(440.0 * (2.0 ** ((midi_note - 69) / 12.0)))


def transcribe_pitched_stem(
    wav_path: Path,
    midi_out_path: Path,
    stem_name: str,
    bpm: float,
    settings: TranscriptionSettings,
) -> list[NoteEvent]:
    """Transcribe a melodic/harmonic stem to cleaned NoteEvents and save MIDI."""
    model = _get_bp_model()
    min_freq = _midi_to_hz(settings.min_midi)
    max_freq = _midi_to_hz(settings.max_midi)

    _, _, raw_events = predict(
        str(wav_path),
        model_or_model_path=model,
        onset_threshold=float(settings.onset_threshold),
        frame_threshold=float(settings.frame_threshold),
        minimum_note_length=float(settings.min_note_length_ms),
        minimum_frequency=min_freq,
        maximum_frequency=max_freq,
        multiple_pitch_bends=False,
        melodia_trick=True,
        midi_tempo=float(bpm),
    )

    events = [
        NoteEvent(
            start=float(start),
            end=max(float(end), float(start) + 0.04),
            pitch=int(pitch),
            velocity=int(np.clip(round(float(amp) * 115 + 12), 20, 127)),
            confidence=float(amp),
        )
        for start, end, pitch, amp, _ in raw_events
        if settings.min_midi <= int(pitch) <= settings.max_midi
    ]

    events = clean_note_events(events, bpm=bpm, settings=settings)
    write_single_stem_midi(events, midi_out_path, stem_name=stem_name, bpm=bpm)
    return events


def clean_note_events(
    events: list[NoteEvent],
    bpm: float,
    settings: TranscriptionSettings,
) -> list[NoteEvent]:
    """Apply distortion harmonic suppression, monophonic filtering, and rhythmic quantization."""
    if not events:
        return []

    notes = sorted(events, key=lambda n: (n.start, -n.confidence, n.pitch))

    if settings.suppress_harmonics:
        notes = _suppress_distortion_harmonics(notes)

    if settings.monophonic:
        notes = _enforce_monophonic(notes)

    step_beats = _GRID_DIVISIONS.get(settings.quantize_grid, 0.0)
    if step_beats > 0.0 and bpm > 0.0:
        notes = _quantize_notes(notes, bpm=bpm, step_beats=step_beats)

    # Drop zero-length artifacts and deduplicate identical pitch/start notes
    deduped: list[NoteEvent] = []
    seen: set[tuple[int, int]] = set()
    for n in sorted(notes, key=lambda x: (x.start, x.pitch)):
        if n.end <= n.start + 0.02:
            continue
        key = (round(n.start * 100), n.pitch)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(n)

    return deduped


def _suppress_distortion_harmonics(notes: list[NoteEvent]) -> list[NoteEvent]:
    """
    Remove weak octave (+12, +24) and fifth (+19) ghost notes produced by
    distorted guitar/bass overtones when a stronger fundamental is sounding.
    """
    harmonic_intervals = {12, 19, 24}
    kept: list[NoteEvent] = []
    for cand in notes:
        is_ghost = False
        for existing in kept:
            if existing.start - 0.06 <= cand.start <= existing.end:
                interval = cand.pitch - existing.pitch
                if interval in harmonic_intervals and cand.confidence < existing.confidence * 0.92:
                    is_ghost = True
                    break
        if not is_ghost:
            kept.append(cand)
    return kept


def _enforce_monophonic(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Keep a single lead line by trimming or dropping weaker overlapping notes."""
    if not notes:
        return []

    ordered = sorted(notes, key=lambda n: (n.start, -n.confidence))
    result: list[NoteEvent] = []
    for n in ordered:
        if not result:
            result.append(n)
            continue
        prev = result[-1]
        if n.start < prev.end:
            # If the new note begins nearly simultaneously and is weaker, drop it
            if n.start - prev.start < 0.045:
                if n.confidence > prev.confidence * 1.1:
                    result[-1] = n
                continue
            # Otherwise truncate previous note cleanly at new note onset
            prev_trimmed_end = max(prev.start + 0.04, n.start)
            result[-1] = NoteEvent(
                start=prev.start,
                end=prev_trimmed_end,
                pitch=prev.pitch,
                velocity=prev.velocity,
                confidence=prev.confidence,
            )
        result.append(n)
    return result


def _quantize_notes(
    notes: list[NoteEvent],
    bpm: float,
    step_beats: float,
) -> list[NoteEvent]:
    """Snap note start and end times to a rhythmic grid."""
    sec_per_beat = 60.0 / bpm
    step_sec = sec_per_beat * step_beats
    quantized: list[NoteEvent] = []
    for n in notes:
        q_start = round(n.start / step_sec) * step_sec
        q_end = round(n.end / step_sec) * step_sec
        if q_end <= q_start:
            q_end = q_start + step_sec
        quantized.append(
            NoteEvent(
                start=max(0.0, q_start),
                end=q_end,
                pitch=n.pitch,
                velocity=n.velocity,
                confidence=n.confidence,
            )
        )
    return quantized


def transcribe_drums_experimental(
    wav_path: Path,
    midi_out_path: Path,
    bpm: float,
    quantize_grid: str = "1/16",
) -> list[NoteEvent]:
    """
    Lightweight experimental drum-hit transcription using band-limited onset detection.
    Maps low-end peaks -> Kick (36), mid snap -> Snare (38), high shimmer -> Hi-Hat (42).
    """
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    if y.size == 0:
        write_single_stem_midi([], midi_out_path, stem_name="drums", bpm=bpm)
        return []

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=256))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    bands = [
        (36, (freqs >= 35) & (freqs <= 140), 1.8, 0.10),    # Kick
        (38, (freqs >= 180) & (freqs <= 2500), 2.1, 0.10),  # Snare
        (42, (freqs >= 5500) & (freqs <= 10500), 1.7, 0.08), # Closed Hi-Hat
    ]

    events: list[NoteEvent] = []
    for midi_pitch, mask, delta_mult, wait_sec in bands:
        band_energy = S[mask, :]
        if band_energy.size == 0:
            continue
        onset_env = librosa.onset.onset_strength(
            S=librosa.amplitude_to_db(band_energy, ref=np.max),
            sr=sr,
            hop_length=256,
        )
        if np.max(onset_env) <= 0:
            continue
        wait_frames = max(1, int(wait_sec * sr / 256))
        peaks = librosa.util.peak_pick(
            onset_env,
            pre_max=3,
            post_max=3,
            pre_avg=6,
            post_avg=6,
            delta=float(np.mean(onset_env) * delta_mult + 0.15),
            wait=wait_frames,
        )
        times = librosa.frames_to_time(peaks, sr=sr, hop_length=256)
        for t, frame_idx in zip(times, peaks):
            vel = int(np.clip(60 + onset_env[frame_idx] * 6, 45, 120))
            events.append(
                NoteEvent(
                    start=float(t),
                    end=float(t) + 0.12,
                    pitch=midi_pitch,
                    velocity=vel,
                    confidence=vel / 127.0,
                )
            )

    step_beats = _GRID_DIVISIONS.get(quantize_grid, 0.25)
    if step_beats > 0:
        events = _quantize_notes(events, bpm=bpm, step_beats=step_beats)

    write_single_stem_midi(events, midi_out_path, stem_name="drums", bpm=bpm)
    return events


def write_single_stem_midi(
    events: list[NoteEvent],
    midi_out_path: Path,
    stem_name: str,
    bpm: float,
) -> Path:
    """Save a list of NoteEvents to a single-instrument MIDI file."""
    return write_multi_stem_midi({stem_name: events}, midi_out_path, bpm=bpm)


def write_multi_stem_midi(
    stems_notes: dict[str, list[NoteEvent]],
    midi_out_path: Path,
    bpm: float,
) -> Path:
    """Combine one or more stems into a standard MIDI file."""
    midi_out_path = Path(midi_out_path)
    midi_out_path.parent.mkdir(parents=True, exist_ok=True)

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    for stem_name, events in stems_notes.items():
        program, is_drum = INSTRUMENT_MIDI_PROGRAMS.get(stem_name, (0, False))
        inst = pretty_midi.Instrument(
            program=program,
            is_drum=is_drum,
            name=stem_name.replace("+", " + ").title(),
        )
        for ev in events:
            inst.notes.append(
                pretty_midi.Note(
                    velocity=ev.velocity,
                    pitch=ev.pitch,
                    start=ev.start,
                    end=ev.end,
                )
            )
        pm.instruments.append(inst)

    pm.write(str(midi_out_path))
    return midi_out_path
