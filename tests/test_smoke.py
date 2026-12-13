"""Smoke & integration test for StemScribe pipeline and native GUI."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stemscribe.bootstrap import setup_environment  # noqa: E402

setup_environment()

from PySide6 import QtCore, QtWidgets  # noqa: E402
from stemscribe.audio_io import estimate_bpm, load_audio, save_wav  # noqa: E402
from stemscribe.bootstrap import resolve_documents_output_root  # noqa: E402
from stemscribe.engraver import render_musicxml_to_svgs  # noqa: E402
from stemscribe.gui import StemScribeWindow  # noqa: E402
from stemscribe.models import SeparationSettings, TranscriptionSettings  # noqa: E402
from stemscribe.pipeline import load_existing_output, transcribe_existing_stems  # noqa: E402


def _make_synth_riff(sr: int = 44100) -> np.ndarray:
    """Create a 3-second distorted-like power riff (E3, G3, A3, B3 with overtones)."""
    freqs = [164.81, 196.00, 220.00, 246.94]
    parts = []
    t_note = np.linspace(0, 0.7, int(sr * 0.7), endpoint=False)
    env = np.minimum(1.0, t_note / 0.02) * np.exp(-t_note * 2.2)
    for f in freqs:
        # Fundamental + strong 2nd & 3rd harmonics + soft clip distortion
        sig = (
            0.8 * np.sin(2 * np.pi * f * t_note)
            + 0.45 * np.sin(2 * np.pi * (2 * f) * t_note)
            + 0.30 * np.sin(2 * np.pi * (3 * f) * t_note)
        ) * env
        sig = np.tanh(sig * 2.5) * 0.5
        parts.append(sig)
    mono = np.concatenate(parts).astype(np.float32)
    return np.stack([mono, mono], axis=0)


def main() -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        out_dir = tmp_dir / "out"
        stems_dir = out_dir / "stems"
        stems_dir.mkdir(parents=True)

        import torch

        guitar_tensor = torch.from_numpy(_make_synth_riff())
        guitar_wav = save_wav(guitar_tensor, 44100, stems_dir / "guitar.wav")

        # Also verify load_audio + BPM estimation
        loaded, sr = load_audio(guitar_wav, target_sr=44100, channels=2)
        assert loaded.shape[0] == 2 and sr == 44100
        bpm = estimate_bpm(loaded, sr)
        print(f"Loaded audio OK ({loaded.shape}), est BPM={bpm}")

        # Run transcription + engraving + PDF export
        tx_cfg = TranscriptionSettings(
            onset_threshold=0.55,
            frame_threshold=0.35,
            min_note_length_ms=80.0,
            quantize_grid="1/16",
            monophonic=True,
            suppress_harmonics=True,
            min_midi=38,
            max_midi=88,
        )
        res = transcribe_existing_stems(
            input_audio=guitar_wav,
            output_dir=tmp_dir / "out",
            stem_paths={"guitar": guitar_wav},
            bpm=120.0,
            sep_settings=SeparationSettings(model_name="htdemucs_6s"),
            custom_settings=tx_cfg,
            progress_cb=lambda p, m: print(f"  [{int(p*100):3d}%] {m}"),
        )

        g_out = res.stems["guitar"]
        print(f"Detected guitar notes: {g_out.note_count}")
        assert g_out.note_count >= 3, "Expected >= 3 notes from synth riff"
        assert g_out.midi_path and g_out.midi_path.is_file()
        assert g_out.musicxml_path and g_out.musicxml_path.is_file()
        assert g_out.pdf_path and g_out.pdf_path.is_file()
        assert g_out.pdf_path.stat().st_size > 1000
        assert res.full_pdf_path and res.full_pdf_path.is_file()

        svgs = render_musicxml_to_svgs(res.full_musicxml_path)
        assert len(svgs) >= 1 and "<svg" in svgs[0]
        print(f"Verovio rendered {len(svgs)} SVG page(s) OK")

        # Verify Documents output root & loading already-edited output
        docs_root = resolve_documents_output_root()
        assert docs_root.name == "StemScribe" and docs_root.is_dir()
        reloaded = load_existing_output(tmp_dir / "out")
        assert "guitar" in reloaded.stems and reloaded.stems["guitar"].note_count == g_out.note_count

        # Smoke test native Yellow-Black desktop UI, default Documents path, and Batch tab
        win = StemScribeWindow(initial_audio=guitar_wav)
        assert str(docs_root) in win.output_edit.text()
        win._load_existing_folder(tmp_dir / "out")
        assert win.stems_table.rowCount() == 1
        assert win.score_combo.count() >= 2
        win._queue_files([guitar_wav])
        assert win.batch_table.rowCount() == 1
        win.show()
        QtCore.QTimer.singleShot(250, win.close)
        app.exec()
        print("GUI smoke test passed!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
