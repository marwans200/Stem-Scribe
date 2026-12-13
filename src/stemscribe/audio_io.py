"""Audio decoding, WAV saving, and tempo estimation."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from stemscribe.bootstrap import resolve_ffmpeg_exe


def load_audio(
    audio_path: Path,
    target_sr: int = 44100,
    channels: int = 2,
) -> tuple[torch.Tensor, int]:
    """Load any common audio file into a float32 torch Tensor of shape (channels, samples)."""
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    data: np.ndarray
    sr: int

    try:
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        # soundfile returns (samples, channels) -> transpose to (channels, samples)
        data = data.T
    except Exception:
        data, sr = _decode_with_ffmpeg(audio_path, target_sr=target_sr, channels=channels)

    # Adjust channel count
    if data.shape[0] == 1 and channels == 2:
        data = np.repeat(data, 2, axis=0)
    elif data.shape[0] > channels:
        if channels == 1:
            data = np.mean(data, axis=0, keepdims=True)
        else:
            data = data[:channels]

    # Resample if needed
    if sr != target_sr:
        resampled = [
            librosa.resample(data[ch], orig_sr=sr, target_sr=target_sr)
            for ch in range(data.shape[0])
        ]
        data = np.stack(resampled, axis=0).astype(np.float32)
        sr = target_sr

    return torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)), sr


def _decode_with_ffmpeg(
    audio_path: Path,
    target_sr: int,
    channels: int,
) -> tuple[np.ndarray, int]:
    """Decode compressed audio (.mp3, .m4a, .aac, .ogg, etc.) via bundled FFmpeg."""
    ffmpeg_exe = resolve_ffmpeg_exe()
    if ffmpeg_exe is None:
        raise RuntimeError(
            "Could not decode audio format directly and FFmpeg was not found."
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        cmd = [
            str(ffmpeg_exe),
            "-y",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-ar",
            str(target_sr),
            "-ac",
            str(channels),
            "-f",
            "wav",
            "-acodec",
            "pcm_f32le",
            str(tmp_wav),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg decode failed: {proc.stderr.strip()}")
        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        return data.T, sr
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)


def save_wav(tensor: torch.Tensor, sr: int, out_path: Path) -> Path:
    """Save a (channels, samples) tensor to 16-bit PCM WAV."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio = tensor.detach().cpu().numpy()
    if audio.ndim == 1:
        audio = audio[None, :]
    # Clip gently to avoid wrap-around distortion
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    sf.write(str(out_path), audio.T, sr, subtype="PCM_16")
    return out_path


def estimate_bpm(audio_tensor: torch.Tensor, sr: int) -> float:
    """Estimate song tempo in BPM (clamped to a musical 50-200 BPM range)."""
    mono = audio_tensor.detach().cpu().numpy()
    if mono.ndim == 2:
        mono = np.mean(mono, axis=0)

    # Analyze at most first 90 seconds for fast CPU execution
    max_samples = sr * 90
    if mono.shape[0] > max_samples:
        mono = mono[:max_samples]

    if sr != 22050:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=22050)
        sr = 22050

    try:
        tempo, _ = librosa.beat.beat_track(y=mono, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0])
        if bpm <= 0 or np.isnan(bpm):
            return 120.0
        while bpm < 55.0:
            bpm *= 2.0
        while bpm > 195.0:
            bpm /= 2.0
        return round(bpm, 1)
    except Exception:
        return 120.0
