"""Application entry point for StemScribe (native GUI + optional CLI)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
from pathlib import Path

from stemscribe.bootstrap import setup_environment


def _configure_logging() -> Path:
    log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "StemScribe"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "stemscribe.log"
    logging.basicConfig(
        filename=str(log_path),
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        filemode="w",
    )
    return log_path


def main(argv: list[str] | None = None) -> int:
    log_path = _configure_logging()
    setup_environment()
    logging.info("StemScribe starting (frozen=%s)", bool(getattr(sys, "_MEIPASS", None)))

    parser = argparse.ArgumentParser(
        prog="StemScribe",
        description="Local ML instrument separator and sheet music transcriber.",
    )
    parser.add_argument(
        "audio",
        nargs="?",
        help="Optional audio file path to open in GUI or transcribe in --cli mode.",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run headless without opening the desktop UI.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output folder (used in --cli mode).",
    )
    parser.add_argument(
        "--model",
        default="htdemucs_6s",
        choices=["htdemucs_6s", "htdemucs", "htdemucs_ft"],
        help="Demucs model name.",
    )
    parser.add_argument(
        "--mode",
        default="full",
        choices=["full", "vocal_remover", "stems_only"],
        help="Processing mode.",
    )
    parser.add_argument(
        "--merge-guitar-other",
        action="store_true",
        help="Merge guitar and other stems (useful for distorted guitars).",
    )
    parser.add_argument(
        "--drums",
        action="store_true",
        help="Also transcribe experimental drum rhythm sheet music.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Verify frozen ML, audio, and engraving modules and log result.",
    )

    args = parser.parse_args(argv)

    if args.self_check:
        try:
            logging.info("Running --self-check...")
            import torch  # noqa: F401
            import torchaudio  # noqa: F401
            import demucs.apply  # noqa: F401
            import demucs.pretrained  # noqa: F401
            import onnxruntime  # noqa: F401
            import basic_pitch  # noqa: F401
            import basic_pitch.inference  # noqa: F401
            import librosa  # noqa: F401
            import music21  # noqa: F401
            import verovio  # noqa: F401
            from PySide6 import QtWidgets
            from stemscribe.bootstrap import resolve_ffmpeg_exe
            from stemscribe import audio_io, engraver, pipeline, separator, transcriber  # noqa: F401

            ffmpeg = resolve_ffmpeg_exe()
            if not ffmpeg or not ffmpeg.is_file():
                raise FileNotFoundError(f"FFmpeg not found: {ffmpeg}")
            if not Path(basic_pitch.ICASSP_2022_MODEL_PATH).is_file():
                raise FileNotFoundError(basic_pitch.ICASSP_2022_MODEL_PATH)
            tk = verovio.toolkit()
            _ = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
            logging.info(
                "Self-check PASSED: torch=%s, verovio=%s, ffmpeg=%s",
                torch.__version__,
                tk.getVersion(),
                ffmpeg,
            )
            return 0
        except Exception:
            logging.error("Self-check FAILED:\n%s", traceback.format_exc())
            return 1

    if args.cli:
        if not args.audio:
            parser.error("--cli mode requires an audio file path.")
        from stemscribe.bootstrap import resolve_documents_output_root
        from stemscribe.models import SeparationSettings
        from stemscribe.pipeline import run_full_pipeline

        in_path = Path(args.audio)
        out_dir = (
            Path(args.output)
            if args.output
            else resolve_documents_output_root() / in_path.stem
        )
        sep_cfg = SeparationSettings(
            model_name=args.model,
            run_mode=args.mode,
            merge_guitar_other=args.merge_guitar_other,
            transcribe_drums=args.drums,
        )
        res = run_full_pipeline(
            input_audio=in_path,
            output_dir=out_dir,
            sep_settings=sep_cfg,
            progress_cb=lambda pct, msg: print(f"[{int(pct*100):3d}%] {msg}", flush=True),
        )
        print(f"Done! Output: {res.output_dir}")
        return 0

    try:
        logging.info("Importing PySide6 and StemScribeWindow...")
        from PySide6 import QtWidgets
        from stemscribe.gui import StemScribeWindow

        app = QtWidgets.QApplication(sys.argv)
        app.setStyle("Fusion")
        app.setApplicationName("StemScribe")
        initial_audio = Path(args.audio) if args.audio else None
        window = StemScribeWindow(initial_audio=initial_audio)
        window.show()
        logging.info("Main window shown: %s", window.windowTitle())
        return app.exec()
    except Exception:
        err_text = traceback.format_exc()
        logging.error("Fatal GUI startup error:\n%s", err_text)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
