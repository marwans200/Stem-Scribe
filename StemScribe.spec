# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for StemScribe (--onedir native Windows GUI executable)."""

from pathlib import Path
import importlib
import imageio_ffmpeg
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH)
SITE_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"

datas = [
    # Basic Pitch ONNX model only (skip TF/CoreML/TFLite models to save space)
    (
        str(SITE_PACKAGES / "basic_pitch" / "saved_models" / "icassp_2022" / "nmp.onnx"),
        "basic_pitch/saved_models/icassp_2022",
    ),
    # Demucs remote model definitions
    (
        str(SITE_PACKAGES / "demucs" / "remote"),
        "demucs/remote",
    ),
    # Verovio SMuFL music fonts & engraving resources
    (
        str(SITE_PACKAGES / "verovio" / "data"),
        "verovio/data",
    ),
    # Bundled offline Demucs models
    (
        str(ROOT / "models"),
        "models",
    ),
]

# Bundle PySide6 plugins explicitly (needed when QtPdf/QtWebEngine are absent)
PYSIDE6_DIR = SITE_PACKAGES / "PySide6"
for plugin_sub in ("platforms", "styles", "imageformats", "iconengines", "multimedia", "tls"):
    plugin_path = PYSIDE6_DIR / "plugins" / plugin_sub
    if plugin_path.is_dir():
        datas.append((str(plugin_path), f"PySide6/plugins/{plugin_sub}"))

# Include librosa & music21 support data (excluding music21's large sample corpus)
datas += collect_data_files("librosa")
datas += collect_data_files("music21", excludes=["corpus/*", "corpus/**"])
datas += collect_data_files("pretty_midi")

binaries = [
    (imageio_ffmpeg.get_ffmpeg_exe(), "."),
]
for qt_ff_dll in PYSIDE6_DIR.glob("*.dll"):
    if qt_ff_dll.name.startswith(("av", "sw")):
        binaries.append((str(qt_ff_dll), "PySide6"))

hiddenimports = (
    collect_submodules("demucs")
    + collect_submodules("basic_pitch")
    + collect_submodules("onnxruntime")
    + collect_submodules("soundfile")
    + collect_submodules("resampy")
    + [
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "PySide6.QtNetwork",
        "PySide6.QtSvg",
        "PySide6.QtSvgWidgets",
        "PySide6.QtMultimedia",
        "verovio",
        "music21.musicxml.m21ToXml",
    ]
)

excludes = [
    "tensorflow",
    "tensorboard",
    "keras",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DAnimation",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.QtDesigner",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "tkinter",
]

a = Analysis(
    [str(ROOT / "src" / "stemscribe" / "main.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(ROOT / "pyinstaller_rthook.py")],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StemScribe",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "stemscribe.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="StemScribe",
)
