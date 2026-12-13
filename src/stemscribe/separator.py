"""Demucs-based local audio stem separation."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

import torch
import yaml
from demucs.apply import BagOfModels, apply_model
from demucs.hf import load_safetensors_model
from demucs.pretrained import get_model

from stemscribe.audio_io import load_audio, save_wav
from stemscribe.bootstrap import resolve_models_dir
from stemscribe.models import SeparationSettings

ProgressCallback = Callable[[float, str], None]

_MODEL_CACHE: dict[str, object] = {}


class SeparationCancelled(Exception):
    """Raised when the user cancels separation mid-run."""


def _load_local_bundled_model(model_name: str):
    """Load a Demucs model directly from local models/ without network calls."""
    models_dir = resolve_models_dir()
    yaml_path = models_dir / f"{model_name}.yaml"
    if not yaml_path.is_file():
        return None

    with open(yaml_path, "r", encoding="utf-8") as fh:
        bag = yaml.safe_load(fh)

    sigs = bag.get("models", [])
    weight_paths = [models_dir / f"{sig}.safetensors" for sig in sigs]
    if not weight_paths or not all(p.is_file() for p in weight_paths):
        return None

    sub_models = [load_safetensors_model(p) for p in weight_paths]
    return BagOfModels(sub_models, bag.get("weights"), bag.get("segment"))


def _get_cached_model(model_name: str):
    if model_name not in _MODEL_CACHE:
        model = _load_local_bundled_model(model_name)
        if model is None:
            model = get_model(model_name)
        model.eval()
        _MODEL_CACHE[model_name] = model
    return _MODEL_CACHE[model_name]


def separate_stems(
    audio_path: Path,
    stems_dir: Path,
    settings: SeparationSettings,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, Path], float]:
    """
    Separate an audio file into instrument WAV stems and return (stem_paths, bpm).

    stem_paths maps instrument name -> wav Path.
    """
    from stemscribe.audio_io import estimate_bpm

    if progress_cb:
        progress_cb(0.02, f"Loading Demucs model ({settings.model_name})...")

    model = _get_cached_model(settings.model_name)
    if cancel_event and cancel_event.is_set():
        raise SeparationCancelled("Cancelled before loading audio.")

    if progress_cb:
        progress_cb(0.08, f"Decoding audio: {audio_path.name}")

    wav, sr = load_audio(
        audio_path,
        target_sr=model.samplerate,
        channels=model.audio_channels,
    )
    bpm = estimate_bpm(wav, sr)

    if cancel_event and cancel_event.is_set():
        raise SeparationCancelled("Cancelled before separation.")

    # Normalize audio as Demucs expects
    ref = wav.mean(0)
    wav_norm = (wav - ref.mean()) / (ref.std() + 1e-8)
    mix = wav_norm.unsqueeze(0)  # (1, channels, samples)
    total_samples = max(1, wav.shape[-1])

    # Count chunks per sub-model (with overlap=0.25) for accurate progress reporting
    completed_chunks = 0
    num_models = len(getattr(model, "models", [model]))
    segment_samples = int(getattr(model, "segment", 7.8) * sr) or total_samples
    step_samples = max(1, int(segment_samples * 0.75))
    chunks_per_model = max(1, 1 + max(0, total_samples - segment_samples + step_samples - 1) // step_samples)
    total_chunks = max(1, num_models * chunks_per_model)

    def _demucs_cb(info: dict) -> None:
        nonlocal completed_chunks
        if cancel_event and cancel_event.is_set():
            raise KeyboardInterrupt("User cancelled separation")
        if info.get("state") == "end":
            completed_chunks += 1
            frac = min(1.0, completed_chunks / total_chunks)
            pct = 0.12 + 0.78 * frac
            if progress_cb:
                progress_cb(
                    pct,
                    f"Separating stems ({completed_chunks}/{total_chunks} chunks)...",
                )

    if progress_cb:
        progress_cb(0.12, f"Running {settings.model_name} on CPU...")

    try:
        with torch.no_grad():
            sources = apply_model(
                model,
                mix,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
                device="cpu",
                callback=_demucs_cb,
            )
    except KeyboardInterrupt as exc:
        raise SeparationCancelled("Separation cancelled by user.") from exc

    # Un-normalize back to original scale
    sources = sources[0] * (ref.std() + 1e-8) + ref.mean()

    stems_dir = Path(stems_dir)
    stems_dir.mkdir(parents=True, exist_ok=True)

    raw_tensors: dict[str, torch.Tensor] = {}
    stem_paths: dict[str, Path] = {}

    for idx, source_name in enumerate(model.sources):
        raw_tensors[source_name] = sources[idx]

    if settings.run_mode == "vocal_remover":
        if "vocals" in raw_tensors:
            stem_paths["vocals"] = save_wav(
                raw_tensors["vocals"], sr, stems_dir / "vocals.wav"
            )
        non_vocal = [t for name, t in raw_tensors.items() if name != "vocals"]
        if non_vocal:
            instrumental = sum(non_vocal[1:], non_vocal[0].clone())
            stem_paths["instrumental"] = save_wav(
                instrumental, sr, stems_dir / "instrumental.wav"
            )
    else:
        for source_name, tensor in raw_tensors.items():
            stem_paths[source_name] = save_wav(
                tensor, sr, stems_dir / f"{source_name}.wav"
            )

        if (
            settings.merge_guitar_other
            and "guitar" in raw_tensors
            and "other" in raw_tensors
        ):
            merged = raw_tensors["guitar"] + raw_tensors["other"]
            stem_paths["guitar+other"] = save_wav(
                merged, sr, stems_dir / "guitar+other.wav"
            )

    if progress_cb:
        progress_cb(0.95, f"Saved {len(stem_paths)} separated stems (est. {bpm:.0f} BPM).")

    return stem_paths, bpm
