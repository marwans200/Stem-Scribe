"""Runtime environment bootstrap for Windows, PySide6, FFmpeg, and PyInstaller."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path


_BOOTSTRAPPED = False


def _open_fallback_stream() -> io.TextIOBase:
    """Return a real writable text stream when sys.stdout/stderr is None in GUI mode."""
    try:
        log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "StemScribe"
        log_dir.mkdir(parents=True, exist_ok=True)
        return open(log_dir / "console.log", "a", encoding="utf-8", buffering=1)
    except Exception:
        return io.StringIO()


def get_bundle_root() -> Path | None:
    """Return PyInstaller _MEIPASS directory if running as a frozen executable."""
    meipass = getattr(sys, "_MEIPASS", None)
    return Path(meipass) if meipass else None


def resolve_models_dir() -> Path:
    """Return the local bundled Demucs models directory."""
    bundle_root = get_bundle_root()
    if bundle_root is not None:
        return bundle_root / "models"
    return Path(__file__).resolve().parents[2] / "models"


def resolve_documents_output_root() -> Path:
    """Return <User Documents>/StemScribe on Windows (or ~/Documents/StemScribe)."""
    docs = Path.home() / "Documents"
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            # CSIDL_MYDOCUMENTS = 5
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
                docs = Path(buf.value)
        except Exception:
            pass
    root = docs / "StemScribe"
    root.mkdir(parents=True, exist_ok=True)
    return root


def setup_environment() -> None:
    """Configure Windows DLL directories, safe stdout/stderr, bundled FFmpeg, and Qt defaults."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    _BOOTSTRAPPED = True

    if sys.stdout is None or sys.stderr is None:
        fallback = _open_fallback_stream()
        if sys.stdout is None:
            sys.stdout = fallback
        if sys.stderr is None:
            sys.stderr = fallback

    # Suppress noisy TensorFlow/CoreML/TFLite missing warnings from basic-pitch
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    bundle_root = get_bundle_root()
    dll_dirs: list[Path] = []
    qt_plugin_dir: Path | None = None

    if bundle_root is not None:
        # Frozen PyInstaller --onedir layout
        dll_dirs.append(bundle_root)
        for sub in ("PySide6", "shiboken6", "torch/lib", "onnxruntime/capi"):
            candidate = bundle_root / sub
            if candidate.is_dir():
                dll_dirs.append(candidate)
        for p_cand in (bundle_root / "PySide6" / "plugins", bundle_root / "_internal" / "PySide6" / "plugins"):
            if p_cand.is_dir():
                qt_plugin_dir = p_cand
                break
    else:
        # Running inside .venv / Python environment
        for entry in sys.path:
            if not entry:
                continue
            sp = Path(entry)
            if sp.name == "site-packages":
                for sub in ("PySide6", "shiboken6", "torch/lib"):
                    candidate = sp / sub
                    if candidate.is_dir():
                        dll_dirs.append(candidate)
                p_cand = sp / "PySide6" / "plugins"
                if qt_plugin_dir is None and p_cand.is_dir():
                    qt_plugin_dir = p_cand

    if qt_plugin_dir is not None:
        os.environ.setdefault("QT_PLUGIN_PATH", str(qt_plugin_dir))

    for d in dll_dirs:
        d_str = str(d)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(d_str)
            except OSError:
                pass
        if d_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")

    # Ensure bundled ffmpeg is visible on PATH
    ffmpeg_exe = resolve_ffmpeg_exe()
    if ffmpeg_exe is not None:
        ffmpeg_dir = str(ffmpeg_exe.parent)
        if ffmpeg_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")


def resolve_ffmpeg_exe() -> Path | None:
    """Locate bundled or system ffmpeg executable."""
    bundle_root = get_bundle_root()
    if bundle_root is not None:
        for candidate in (
            bundle_root / "ffmpeg.exe",
            bundle_root / "bin" / "ffmpeg.exe",
        ):
            if candidate.is_file():
                return candidate

    try:
        import imageio_ffmpeg

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if exe.is_file():
            return exe
    except Exception:
        pass

    return None
