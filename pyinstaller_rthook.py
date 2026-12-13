"""PyInstaller runtime hook to configure Windows DLL search paths and Qt plugins."""

import os
import sys
from pathlib import Path

meipass = getattr(sys, "_MEIPASS", None)
if meipass:
    root = Path(meipass)
    for candidate in (
        root,
        root / "PySide6",
        root / "shiboken6",
        root / "torch" / "lib",
        root / "onnxruntime" / "capi",
    ):
        if candidate.is_dir():
            c_str = str(candidate)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(c_str)
                except OSError:
                    pass
            if c_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = c_str + os.pathsep + os.environ.get("PATH", "")

    for plugin_dir in (root / "PySide6" / "plugins", root / "plugins"):
        if plugin_dir.is_dir():
            os.environ.setdefault("QT_PLUGIN_PATH", str(plugin_dir))
            break
