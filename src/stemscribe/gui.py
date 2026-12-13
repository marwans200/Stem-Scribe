"""Native PySide6 desktop GUI for StemScribe (Yellow & Black studio edition)."""

from __future__ import annotations

import logging
import re
import shutil
import threading
import time
import traceback
from pathlib import Path

from PySide6 import QtCore, QtGui, QtMultimedia, QtNetwork, QtSvgWidgets, QtWidgets  # noqa: F401

from stemscribe import __app_name__, __version__
from stemscribe.bootstrap import resolve_documents_output_root
from stemscribe.models import (
    PRESET_PROFILES,
    PipelineResult,
    SeparationSettings,
    TranscriptionSettings,
)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma", ".opus"}

YELLOW_BLACK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #000000;
    color: #ffff5e;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QLabel {
    background-color: transparent;
    color: #ffff5e;
}
QGroupBox {
    background-color: #000000;
    border: 2px solid #ffff5e;
    border-radius: 0px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 700;
    color: #ffff5e;
}
QGroupBox::title {
    subcontrol-origin: margin;
    background-color: #000000;
    left: 10px;
    padding: 0 6px;
}
QLineEdit, QComboBox, QPlainTextEdit, QTableWidget {
    background-color: #000000;
    border: 1px solid #ffff5e;
    border-radius: 0px;
    padding: 6px 8px;
    color: #ffffff;
    selection-background-color: #ffff5e;
    selection-color: #000000;
}
QComboBox QAbstractItemView {
    background-color: #000000;
    color: #ffff5e;
    border: 1px solid #ffff5e;
    selection-background-color: #ffff5e;
    selection-color: #000000;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QPushButton {
    background-color: #000000;
    border: 1px solid #ffff5e;
    border-radius: 0px;
    padding: 7px 12px;
    color: #ffff5e;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #ffff5e;
    color: #000000;
}
QPushButton:disabled {
    background-color: #000000;
    color: #555533;
    border-color: #444422;
}
QPushButton#primaryBtn {
    background-color: #ffff5e;
    border: 2px solid #ffff5e;
    color: #000000;
    font-weight: 700;
    padding: 10px 14px;
}
QPushButton#primaryBtn:hover {
    background-color: #ffffff;
    border-color: #ffffff;
    color: #000000;
}
QPushButton#primaryBtn:disabled {
    background-color: #2a2a12;
    color: #777733;
    border-color: #444422;
}
QPushButton#dangerBtn {
    background-color: #000000;
    border: 1px solid #ff5e5e;
    color: #ff5e5e;
}
QPushButton#dangerBtn:hover {
    background-color: #ff5e5e;
    color: #000000;
}
QTabWidget::pane {
    border: 2px solid #ffff5e;
    border-radius: 0px;
    background-color: #000000;
    top: -1px;
}
QTabBar::tab {
    background-color: #000000;
    border: 1px solid #ffff5e;
    border-bottom: none;
    border-radius: 0px;
    padding: 8px 16px;
    margin-right: 4px;
    color: #ffff5e;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #ffff5e;
    border-color: #ffff5e;
    color: #000000;
    font-weight: 700;
}
QProgressBar {
    background-color: #000000;
    border: 1px solid #ffff5e;
    border-radius: 0px;
    text-align: center;
    height: 18px;
    color: #ffffff;
    font-weight: 700;
}
QProgressBar::chunk {
    background-color: #ffff5e;
    border-radius: 0px;
}
QHeaderView::section {
    background-color: #ffff5e;
    color: #000000;
    border: none;
    border-right: 1px solid #000000;
    padding: 6px;
    font-weight: 700;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #000000;
    border: 1px solid #ffff5e;
    border-radius: 0px;
}
QSlider::sub-page:horizontal {
    background: #ffff5e;
    border-radius: 0px;
}
QSlider::handle:horizontal {
    background: #ffff5e;
    border: 1px solid #000000;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 0px;
}
QCheckBox {
    color: #ffffff;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 0px;
    border: 1px solid #ffff5e;
    background-color: #000000;
}
QCheckBox::indicator:checked {
    background-color: #ffff5e;
    border-color: #ffff5e;
}
QScrollBar:vertical, QScrollBar:horizontal {
    background: #000000;
    border: 1px solid #333318;
    width: 12px;
    height: 12px;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #ffff5e;
    min-height: 20px;
}
"""


def _natural_sort_key(path: Path) -> list:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


class PipelineWorker(QtCore.QObject):
    """Runs ML stem separation and transcription on a background thread."""

    progress = QtCore.Signal(float, str)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(
        self,
        mode: str,
        input_audio: Path,
        output_dir: Path,
        sep_settings: SeparationSettings,
        tx_settings: TranscriptionSettings | None,
        existing_stems: dict[str, Path] | None = None,
        existing_bpm: float = 120.0,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.input_audio = input_audio
        self.output_dir = output_dir
        self.sep_settings = sep_settings
        self.tx_settings = tx_settings
        self.existing_stems = existing_stems or {}
        self.existing_bpm = existing_bpm
        self.cancel_event = threading.Event()

    def run(self) -> None:
        def _cb(frac: float, msg: str) -> None:
            self.progress.emit(frac, msg)

        try:
            self.progress.emit(0.01, "Loading ML audio & engraving engines...")
            from stemscribe.pipeline import run_full_pipeline, transcribe_existing_stems

            if self.mode == "retranscribe":
                result = transcribe_existing_stems(
                    input_audio=self.input_audio,
                    output_dir=self.output_dir,
                    stem_paths=self.existing_stems,
                    bpm=self.existing_bpm,
                    sep_settings=self.sep_settings,
                    custom_settings=self.tx_settings,
                    progress_cb=_cb,
                    progress_offset=0.0,
                    cancel_event=self.cancel_event,
                )
            else:
                result = run_full_pipeline(
                    input_audio=self.input_audio,
                    output_dir=self.output_dir,
                    sep_settings=self.sep_settings,
                    custom_settings=self.tx_settings,
                    progress_cb=_cb,
                    cancel_event=self.cancel_event,
                )
            self.finished.emit(result)
        except Exception as exc:
            if type(exc).__name__ == "SeparationCancelled":
                self.cancelled.emit()
            else:
                logging.error("Pipeline error:\n%s", traceback.format_exc())
                self.failed.emit(f"{type(exc).__name__}: {exc}")


class BatchWorker(QtCore.QObject):
    """Processes an entire album or multi-track queue sequentially."""

    track_started = QtCore.Signal(int, str)
    track_progress = QtCore.Signal(int, float, str)
    track_done = QtCore.Signal(int, object)
    track_failed = QtCore.Signal(int, str)
    batch_finished = QtCore.Signal(bool)  # True if cancelled

    def __init__(
        self,
        items: list[tuple[Path, Path]],
        sep_settings: SeparationSettings,
        tx_settings: TranscriptionSettings | None,
    ) -> None:
        super().__init__()
        self.items = items
        self.sep_settings = sep_settings
        self.tx_settings = tx_settings
        self.cancel_event = threading.Event()

    def run(self) -> None:
        from stemscribe.pipeline import run_full_pipeline

        cancelled = False
        for idx, (audio_path, out_dir) in enumerate(self.items):
            if self.cancel_event.is_set():
                cancelled = True
                break
            self.track_started.emit(idx, audio_path.name)
            try:
                res = run_full_pipeline(
                    input_audio=audio_path,
                    output_dir=out_dir,
                    sep_settings=self.sep_settings,
                    custom_settings=self.tx_settings,
                    progress_cb=lambda frac, msg, i=idx: self.track_progress.emit(i, frac, msg),
                    cancel_event=self.cancel_event,
                )
                self.track_done.emit(idx, res)
            except Exception as exc:
                if type(exc).__name__ == "SeparationCancelled":
                    cancelled = True
                    break
                logging.error("Batch error on %s:\n%s", audio_path, traceback.format_exc())
                self.track_failed.emit(idx, f"{type(exc).__name__}: {exc}")

        self.batch_finished.emit(cancelled)


class StemScribeWindow(QtWidgets.QMainWindow):
    """Main desktop window for StemScribe."""

    def __init__(self, initial_audio: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"{__app_name__} v{__version__} — Local Stem Separator & Sheet Music")
        self.resize(1260, 820)
        self.setAcceptDrops(True)

        self._worker_thread: threading.Thread | None = None
        self._worker: PipelineWorker | None = None
        self._batch_thread: threading.Thread | None = None
        self._batch_worker: BatchWorker | None = None
        self._last_result: PipelineResult | None = None
        self._current_svgs: list[str] = []
        self._current_page: int = 0
        self._svg_zoom: float = 1.0
        self._score_map: dict[str, tuple[Path, Path | None]] = {}
        self._batch_items: list[tuple[Path, Path]] = []
        self._batch_results: dict[int, PipelineResult] = {}

        # Audio playback
        self._audio_output = QtMultimedia.QAudioOutput(self)
        self._audio_output.setVolume(0.85)
        self._player = QtMultimedia.QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_output)
        self._player.positionChanged.connect(self._on_player_pos)
        self._player.durationChanged.connect(self._on_player_dur)
        self._player.playbackStateChanged.connect(self._on_player_state)
        self._seeking = False

        self._build_ui()
        self.setWindowIcon(self._make_checker_icon())
        self.setStyleSheet(YELLOW_BLACK_STYLESHEET)
        self._refresh_saved_projects()

        if initial_audio and initial_audio.is_file():
            self._set_input_audio(initial_audio)

    # ------------------------------------------------------------------ UI setup

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_layout = QtWidgets.QHBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        left_scroll = QtWidgets.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(420)
        left_scroll.setMaximumWidth(480)

        left_container = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_container)
        left_layout.setContentsMargins(2, 2, 6, 2)
        left_layout.setSpacing(8)
        left_scroll.setWidget(left_container)

        self._build_io_group(left_layout)
        self._build_separation_group(left_layout)
        self._build_transcription_group(left_layout)
        self._build_action_area(left_layout)
        left_layout.addStretch(1)

        self.tabs = QtWidgets.QTabWidget()
        self._build_stems_tab()
        self._build_score_tab()
        self._build_batch_tab()
        self._build_logs_tab()

        splitter.addWidget(left_scroll)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _build_io_group(self, parent_layout: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("1. Song && Output Folder (Documents\\StemScribe)")
        lay = QtWidgets.QVBoxLayout(box)

        row1 = QtWidgets.QHBoxLayout()
        self.input_edit = QtWidgets.QLineEdit()
        self.input_edit.setPlaceholderText("Drop an audio file (.mp3, .wav, .flac, .m4a)...")
        browse_in = QtWidgets.QPushButton("Browse...")
        browse_in.clicked.connect(self._browse_audio)
        row1.addWidget(self.input_edit, 1)
        row1.addWidget(browse_in)
        lay.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        self.output_edit = QtWidgets.QLineEdit()
        self.output_edit.setPlaceholderText(str(resolve_documents_output_root() / "<Song>"))
        browse_out = QtWidgets.QPushButton("Folder...")
        browse_out.clicked.connect(self._browse_output)
        row2.addWidget(self.output_edit, 1)
        row2.addWidget(browse_out)
        lay.addLayout(row2)

        parent_layout.addWidget(box)

    def _build_separation_group(self, parent_layout: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("2. Mode && Instrument Separation")
        lay = QtWidgets.QVBoxLayout(box)

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("Mode:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("Full Stems + Sheet Music (MIDI & PDF)", "full")
        self.mode_combo.addItem("Vocal Remover Only (Vocals + Instrumental)", "vocal_remover")
        self.mode_combo.addItem("All Stems Audio Only (No Sheet Music)", "stems_only")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_or_model_changed)
        mode_row.addWidget(self.mode_combo, 1)
        lay.addLayout(mode_row)

        model_row = QtWidgets.QHBoxLayout()
        model_row.addWidget(QtWidgets.QLabel("Model:"))
        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.addItem("htdemucs_6s (6 Stems: +Guitar, Piano)", "htdemucs_6s")
        self.model_combo.addItem("htdemucs (4 Stems: Faster on CPU)", "htdemucs")
        self.model_combo.addItem("htdemucs_ft (4 Stems: Highest Quality)", "htdemucs_ft")
        self.model_combo.currentIndexChanged.connect(self._on_mode_or_model_changed)
        model_row.addWidget(self.model_combo, 1)
        lay.addLayout(model_row)

        self.merge_guitar_cb = QtWidgets.QCheckBox(
            "Merge Guitar + Other (for distorted rock/metal)"
        )
        self.merge_guitar_cb.setChecked(True)
        lay.addWidget(self.merge_guitar_cb)

        self.drums_cb = QtWidgets.QCheckBox(
            "Transcribe Drums (experimental rhythm)"
        )
        self.drums_cb.setChecked(False)
        lay.addWidget(self.drums_cb)

        parent_layout.addWidget(box)

    def _build_transcription_group(self, parent_layout: QtWidgets.QVBoxLayout) -> None:
        self.tx_group = QtWidgets.QGroupBox("3. Transcription && Distortion Cleanup")
        lay = QtWidgets.QVBoxLayout(self.tx_group)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("Profile:"))
        self.preset_combo = QtWidgets.QComboBox()
        for name in PRESET_PROFILES:
            self.preset_combo.addItem(name)
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        preset_row.addWidget(self.preset_combo, 1)
        lay.addLayout(preset_row)

        self.custom_panel = QtWidgets.QWidget()
        c_lay = QtWidgets.QVBoxLayout(self.custom_panel)
        c_lay.setContentsMargins(0, 4, 0, 0)
        c_lay.setSpacing(6)

        self.onset_slider, self.onset_lbl = self._make_slider_row(
            c_lay, "Note Sensitivity (Onset):", 25, 85, 58, lambda v: f"{v/100:.2f}"
        )
        self.frame_slider, self.frame_lbl = self._make_slider_row(
            c_lay, "Harmonic Gate (Frame):", 15, 70, 38, lambda v: f"{v/100:.2f}"
        )
        self.minlen_slider, self.minlen_lbl = self._make_slider_row(
            c_lay, "Min Note Length:", 40, 250, 90, lambda v: f"{v} ms"
        )

        grid_row = QtWidgets.QHBoxLayout()
        grid_row.addWidget(QtWidgets.QLabel("Quantize Grid:"))
        self.grid_combo = QtWidgets.QComboBox()
        self.grid_combo.addItems(["1/16", "1/8", "1/8t", "1/4", "Off"])
        grid_row.addWidget(self.grid_combo, 1)
        c_lay.addLayout(grid_row)

        self.mono_cb = QtWidgets.QCheckBox("Monophonic Lead Mode (solos / vocals)")
        self.harmonics_cb = QtWidgets.QCheckBox(
            "Suppress Distortion Harmonics (+8ve / +5th)"
        )
        self.harmonics_cb.setChecked(True)
        c_lay.addWidget(self.mono_cb)
        c_lay.addWidget(self.harmonics_cb)

        lay.addWidget(self.custom_panel)
        self._on_preset_changed(self.preset_combo.currentText())

        parent_layout.addWidget(self.tx_group)

    def _make_slider_row(
        self,
        parent_layout: QtWidgets.QVBoxLayout,
        label_text: str,
        min_v: int,
        max_v: int,
        init_v: int,
        fmt_fn,
    ) -> tuple[QtWidgets.QSlider, QtWidgets.QLabel]:
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel(label_text))
        val_lbl = QtWidgets.QLabel(fmt_fn(init_v))
        val_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        top.addWidget(val_lbl)
        parent_layout.addLayout(top)

        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(min_v, max_v)
        slider.setValue(init_v)
        slider.valueChanged.connect(lambda v: val_lbl.setText(fmt_fn(v)))
        parent_layout.addWidget(slider)
        return slider, val_lbl

    def _build_action_area(self, parent_layout: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("Run")
        lay = QtWidgets.QVBoxLayout(box)

        self.run_btn = QtWidgets.QPushButton("Run Separation")
        self.run_btn.setObjectName("primaryBtn")
        self.run_btn.clicked.connect(lambda: self._start_pipeline("full"))
        lay.addWidget(self.run_btn)

        sub_row = QtWidgets.QHBoxLayout()
        self.retranscribe_btn = QtWidgets.QPushButton("Re-Transcribe Stems")
        self.retranscribe_btn.setEnabled(False)
        self.retranscribe_btn.setToolTip(
            "Re-run MIDI & sheet music transcription with new sliders without re-running Demucs"
        )
        self.retranscribe_btn.clicked.connect(lambda: self._start_pipeline("retranscribe"))

        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_pipeline)

        sub_row.addWidget(self.retranscribe_btn, 1)
        sub_row.addWidget(self.cancel_btn)
        lay.addLayout(sub_row)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        lay.addWidget(self.progress_bar)

        self.status_lbl = QtWidgets.QLabel("Ready. Drop a song or load saved outputs.")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("color: #a1a1aa;")
        lay.addWidget(self.status_lbl)

        parent_layout.addWidget(box)

    def _build_stems_tab(self) -> None:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        # Saved / already edited playback bar
        saved_box = QtWidgets.QGroupBox("Playback Already Edited / Saved Sounds")
        s_lay = QtWidgets.QHBoxLayout(saved_box)
        self.saved_combo = QtWidgets.QComboBox()
        self.saved_combo.setMinimumWidth(200)
        load_saved_btn = QtWidgets.QPushButton("Load Selected")
        load_saved_btn.clicked.connect(self._load_selected_saved_project)
        refresh_saved_btn = QtWidgets.QPushButton("Refresh")
        refresh_saved_btn.clicked.connect(self._refresh_saved_projects)
        browse_saved_btn = QtWidgets.QPushButton("Browse Output Folder...")
        browse_saved_btn.clicked.connect(self._browse_existing_output)
        play_any_btn = QtWidgets.QPushButton("Play Any Audio File...")
        play_any_btn.clicked.connect(self._play_arbitrary_audio)
        s_lay.addWidget(self.saved_combo, 1)
        s_lay.addWidget(load_saved_btn)
        s_lay.addWidget(refresh_saved_btn)
        s_lay.addWidget(browse_saved_btn)
        s_lay.addWidget(play_any_btn)
        lay.addWidget(saved_box)

        self.summary_lbl = QtWidgets.QLabel("No song processed or loaded yet.")
        self.summary_lbl.setStyleSheet("font-size: 14px; font-weight: 700; color: #ffff5e;")
        lay.addWidget(self.summary_lbl)

        player_box = QtWidgets.QGroupBox("Stem Audio Player")
        p_lay = QtWidgets.QVBoxLayout(player_box)
        ctrl_row = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_play)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_play)
        self.now_playing_lbl = QtWidgets.QLabel("Select a stem below or load a saved sound to listen")
        self.now_playing_lbl.setStyleSheet("color: #a1a1aa;")
        ctrl_row.addWidget(self.play_btn)
        ctrl_row.addWidget(self.stop_btn)
        ctrl_row.addWidget(self.now_playing_lbl, 1)
        ctrl_row.addWidget(QtWidgets.QLabel("Vol:"))
        vol_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        vol_slider.setRange(0, 100)
        vol_slider.setValue(85)
        vol_slider.setFixedWidth(90)
        vol_slider.valueChanged.connect(lambda v: self._audio_output.setVolume(v / 100.0))
        ctrl_row.addWidget(vol_slider)
        p_lay.addLayout(ctrl_row)

        seek_row = QtWidgets.QHBoxLayout()
        self.seek_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
        self.seek_slider.sliderReleased.connect(self._finish_seek)
        self.time_lbl = QtWidgets.QLabel("00:00 / 00:00")
        seek_row.addWidget(self.seek_slider, 1)
        seek_row.addWidget(self.time_lbl)
        p_lay.addLayout(seek_row)
        lay.addWidget(player_box)

        self.stems_table = QtWidgets.QTableWidget(0, 6)
        self.stems_table.setHorizontalHeaderLabels(
            ["Instrument", "Notes", "Listen", "Save WAV", "Score", "MIDI"]
        )
        header = self.stems_table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4, 5):
            header.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.stems_table.verticalHeader().setVisible(False)
        self.stems_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stems_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        lay.addWidget(self.stems_table, 1)

        out_row = QtWidgets.QHBoxLayout()
        self.open_folder_btn = QtWidgets.QPushButton("Open Output Folder")
        self.open_folder_btn.setEnabled(False)
        self.open_folder_btn.clicked.connect(self._open_output_folder)
        self.open_stems_btn = QtWidgets.QPushButton("Open Stems Audio Folder")
        self.open_stems_btn.setEnabled(False)
        self.open_stems_btn.clicked.connect(self._open_stems_folder)
        self.open_full_pdf_btn = QtWidgets.QPushButton("Open Full Score PDF")
        self.open_full_pdf_btn.setEnabled(False)
        self.open_full_pdf_btn.clicked.connect(self._open_full_pdf)
        self.open_full_xml_btn = QtWidgets.QPushButton("Open Full MusicXML")
        self.open_full_xml_btn.setEnabled(False)
        self.open_full_xml_btn.clicked.connect(self._open_full_xml)
        out_row.addWidget(self.open_folder_btn)
        out_row.addWidget(self.open_stems_btn)
        out_row.addWidget(self.open_full_pdf_btn)
        out_row.addWidget(self.open_full_xml_btn)
        out_row.addStretch(1)
        lay.addLayout(out_row)

        self.tabs.addTab(tab, "Stems && Player")

    def _build_score_tab(self) -> None:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        toolbar = QtWidgets.QHBoxLayout()
        toolbar.addWidget(QtWidgets.QLabel("Part:"))
        self.score_combo = QtWidgets.QComboBox()
        self.score_combo.setMinimumWidth(180)
        self.score_combo.currentTextChanged.connect(self._load_selected_score)
        toolbar.addWidget(self.score_combo)

        self.prev_page_btn = QtWidgets.QPushButton("< Prev")
        self.prev_page_btn.clicked.connect(lambda: self._change_page(-1))
        self.page_lbl = QtWidgets.QLabel("Page 0 / 0")
        self.next_page_btn = QtWidgets.QPushButton("Next >")
        self.next_page_btn.clicked.connect(lambda: self._change_page(1))
        toolbar.addSpacing(12)
        toolbar.addWidget(self.prev_page_btn)
        toolbar.addWidget(self.page_lbl)
        toolbar.addWidget(self.next_page_btn)

        toolbar.addSpacing(12)
        zoom_out = QtWidgets.QPushButton("-")
        zoom_out.setFixedWidth(32)
        zoom_out.clicked.connect(lambda: self._set_zoom(self._svg_zoom * 0.85))
        zoom_reset = QtWidgets.QPushButton("100%")
        zoom_reset.clicked.connect(lambda: self._set_zoom(1.0))
        zoom_in = QtWidgets.QPushButton("+")
        zoom_in.setFixedWidth(32)
        zoom_in.clicked.connect(lambda: self._set_zoom(self._svg_zoom * 1.18))
        toolbar.addWidget(zoom_out)
        toolbar.addWidget(zoom_reset)
        toolbar.addWidget(zoom_in)

        toolbar.addStretch(1)
        self.export_pdf_btn = QtWidgets.QPushButton("Save PDF As...")
        self.export_pdf_btn.setEnabled(False)
        self.export_pdf_btn.clicked.connect(self._save_pdf_as)
        toolbar.addWidget(self.export_pdf_btn)
        lay.addLayout(toolbar)

        self.score_scroll = QtWidgets.QScrollArea()
        self.score_scroll.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.score_scroll.setStyleSheet("background-color: #000000; border: 1px solid #ffff5e;")
        self.svg_widget = QtSvgWidgets.QSvgWidget()
        self.svg_widget.setStyleSheet("background-color: #ffffff;")
        self.score_scroll.setWidget(self.svg_widget)
        lay.addWidget(self.score_scroll, 1)

        self.tabs.addTab(tab, "Sheet Music Preview")

    def _build_batch_tab(self) -> None:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        top_box = QtWidgets.QGroupBox("Album / Batch Queue (Uses Selected Mode, Model && Cleanup)")
        t_lay = QtWidgets.QVBoxLayout(top_box)

        btn_row = QtWidgets.QHBoxLayout()
        add_files_btn = QtWidgets.QPushButton("Add Songs...")
        add_files_btn.clicked.connect(self._batch_add_files)
        add_album_btn = QtWidgets.QPushButton("Add Entire Album Folder...")
        add_album_btn.clicked.connect(self._batch_add_album)
        clear_btn = QtWidgets.QPushButton("Clear Queue")
        clear_btn.clicked.connect(self._batch_clear)
        btn_row.addWidget(add_files_btn)
        btn_row.addWidget(add_album_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch(1)
        t_lay.addLayout(btn_row)

        name_row = QtWidgets.QHBoxLayout()
        name_row.addWidget(QtWidgets.QLabel("Documents Subfolder:"))
        self.batch_name_edit = QtWidgets.QLineEdit(f"Album_{time.strftime('%Y%m%d_%H%M')}")
        name_row.addWidget(self.batch_name_edit, 1)
        t_lay.addLayout(name_row)
        lay.addWidget(top_box)

        self.batch_table = QtWidgets.QTableWidget(0, 4)
        self.batch_table.setHorizontalHeaderLabels(["Track", "Status", "Source File", "Output Folder"])
        b_head = self.batch_table.horizontalHeader()
        b_head.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        b_head.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        b_head.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        b_head.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.batch_table.verticalHeader().setVisible(False)
        self.batch_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.batch_table.cellDoubleClicked.connect(self._on_batch_row_double_click)
        lay.addWidget(self.batch_table, 1)

        run_row = QtWidgets.QHBoxLayout()
        self.batch_run_btn = QtWidgets.QPushButton("Run Batch Queue")
        self.batch_run_btn.setObjectName("primaryBtn")
        self.batch_run_btn.clicked.connect(self._start_batch)
        self.batch_cancel_btn = QtWidgets.QPushButton("Cancel Batch")
        self.batch_cancel_btn.setObjectName("dangerBtn")
        self.batch_cancel_btn.setEnabled(False)
        self.batch_cancel_btn.clicked.connect(self._cancel_batch)
        self.batch_status_lbl = QtWidgets.QLabel("Double-click any finished row to load into player.")
        self.batch_status_lbl.setStyleSheet("color: #a1a1aa;")
        run_row.addWidget(self.batch_run_btn)
        run_row.addWidget(self.batch_cancel_btn)
        run_row.addWidget(self.batch_status_lbl, 1)
        lay.addLayout(run_row)

        self.batch_progress = QtWidgets.QProgressBar()
        self.batch_progress.setRange(0, 100)
        self.batch_progress.setValue(0)
        lay.addWidget(self.batch_progress)

        self.tabs.addTab(tab, "Batch / Album")

    def _build_logs_tab(self) -> None:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        lay.addWidget(self.log_view)
        self.tabs.addTab(tab, "Logs")

    # ------------------------------------------------------------------ Drag & Drop / Pickers

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                p = Path(url.toLocalFile())
                if p.is_dir() or p.suffix.lower() in AUDIO_EXTENSIONS:
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        audio_paths: list[Path] = []
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_dir():
                self._queue_album_folder(p)
                self.tabs.setCurrentIndex(2)
                return
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
                audio_paths.append(p)
        if len(audio_paths) == 1:
            self._set_input_audio(audio_paths[0])
        elif len(audio_paths) > 1:
            self._queue_files(audio_paths)
            self.tabs.setCurrentIndex(2)

    def _browse_audio(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Song / Audio File",
            str(Path.home()),
            "Audio Files (*.mp3 *.wav *.flac *.m4a *.ogg *.aac *.wma *.opus);;All Files (*.*)",
        )
        if path:
            self._set_input_audio(Path(path))

    def _browse_output(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder",
            self.output_edit.text() or str(resolve_documents_output_root()),
        )
        if folder:
            self.output_edit.setText(folder)

    def _set_input_audio(self, path: Path) -> None:
        self.input_edit.setText(str(path))
        default_out = resolve_documents_output_root() / path.stem
        self.output_edit.setText(str(default_out))
        self._last_result = None
        self.retranscribe_btn.setEnabled(False)
        self._append_log(f"Loaded audio: {path} -> output: {default_out}")

    def _on_mode_or_model_changed(self) -> None:
        run_mode = self.mode_combo.currentData()
        is_full = run_mode == "full"
        is_6s = self.model_combo.currentData() == "htdemucs_6s"
        self.merge_guitar_cb.setEnabled(is_6s and run_mode != "vocal_remover")
        self.drums_cb.setEnabled(is_full)
        self.tx_group.setEnabled(is_full)
        if run_mode == "vocal_remover":
            self.run_btn.setText("Remove Vocals (Vocals + Instrumental)")
        elif run_mode == "stems_only":
            self.run_btn.setText("Separate Stems Audio Only")
        else:
            self.run_btn.setText("Separate && Create Sheet Music")

    def _on_preset_changed(self, text: str) -> None:
        cfg = PRESET_PROFILES.get(text)
        is_auto = cfg is None
        self.custom_panel.setEnabled(not is_auto)
        if cfg is not None:
            self.onset_slider.setValue(int(round(cfg.onset_threshold * 100)))
            self.frame_slider.setValue(int(round(cfg.frame_threshold * 100)))
            self.minlen_slider.setValue(int(round(cfg.min_note_length_ms)))
            idx = self.grid_combo.findText(cfg.quantize_grid)
            if idx >= 0:
                self.grid_combo.setCurrentIndex(idx)
            self.mono_cb.setChecked(cfg.monophonic)
            self.harmonics_cb.setChecked(cfg.suppress_harmonics)

    # ------------------------------------------------------------------ Saved / Edited Playback

    def _refresh_saved_projects(self) -> None:
        root = resolve_documents_output_root()
        self.saved_combo.clear()
        candidates: list[Path] = []
        if root.is_dir():
            for p in sorted(root.iterdir()):
                if not p.is_dir():
                    continue
                if (p / "stems").is_dir() or any(
                    f.suffix.lower() in AUDIO_EXTENSIONS for f in p.iterdir() if f.is_file()
                ):
                    candidates.append(p)
                else:
                    # Also check one level deep (e.g. album folders)
                    for sub in sorted(p.iterdir()):
                        if sub.is_dir() and (sub / "stems").is_dir():
                            candidates.append(sub)

        if not candidates:
            self.saved_combo.addItem("(No saved outputs in Documents\\StemScribe yet)", "")
            return

        for p in candidates:
            rel = str(p.relative_to(root))
            self.saved_combo.addItem(rel, str(p))

    def _load_selected_saved_project(self) -> None:
        path_str = self.saved_combo.currentData()
        if not path_str:
            return
        self._load_existing_folder(Path(path_str))

    def _browse_existing_output(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Existing StemScribe Output Folder", str(resolve_documents_output_root())
        )
        if folder:
            self._load_existing_folder(Path(folder))

    def _load_existing_folder(self, folder: Path) -> None:
        try:
            from stemscribe.pipeline import load_existing_output

            res = load_existing_output(folder)
            self._last_result = res
            self.output_edit.setText(str(folder))
            self.retranscribe_btn.setEnabled(True)
            self._populate_results(res)
            self.status_lbl.setText(f"Loaded saved output: {folder.name}")
            self._append_log(f"Loaded saved folder: {folder}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Could Not Load Output", str(exc))

    def _play_arbitrary_audio(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Play Audio File",
            str(resolve_documents_output_root()),
            "Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg *.aac);;All Files (*.*)",
        )
        if path:
            p = Path(path)
            self._play_wav(p, p.stem)

    # ------------------------------------------------------------------ Single Pipeline execution

    def _current_sep_settings(self) -> SeparationSettings:
        return SeparationSettings(
            model_name=self.model_combo.currentData(),
            run_mode=self.mode_combo.currentData(),
            merge_guitar_other=self.merge_guitar_cb.isChecked() and self.merge_guitar_cb.isEnabled(),
            transcribe_drums=self.drums_cb.isChecked() and self.drums_cb.isEnabled(),
        )

    def _current_tx_settings(self) -> TranscriptionSettings | None:
        preset_name = self.preset_combo.currentText()
        if PRESET_PROFILES.get(preset_name) is None:
            return None
        return TranscriptionSettings(
            onset_threshold=self.onset_slider.value() / 100.0,
            frame_threshold=self.frame_slider.value() / 100.0,
            min_note_length_ms=float(self.minlen_slider.value()),
            quantize_grid=self.grid_combo.currentText(),
            monophonic=self.mono_cb.isChecked(),
            suppress_harmonics=self.harmonics_cb.isChecked(),
        )

    def _start_pipeline(self, mode: str) -> None:
        if self._worker_thread is not None or self._batch_thread is not None:
            return

        in_text = self.input_edit.text().strip()
        if mode != "retranscribe":
            if not in_text:
                QtWidgets.QMessageBox.warning(self, "No Audio Selected", "Please choose an audio file first.")
                return
            input_path = Path(in_text)
            if not input_path.is_file():
                QtWidgets.QMessageBox.warning(self, "File Not Found", f"Cannot find file:\n{input_path}")
                return
        else:
            if self._last_result is None:
                return
            input_path = self._last_result.input_audio

        out_text = self.output_edit.text().strip()
        output_dir = (
            Path(out_text)
            if out_text
            else (resolve_documents_output_root() / input_path.stem)
        )
        self.output_edit.setText(str(output_dir))

        sep_cfg = self._current_sep_settings()
        if mode == "retranscribe":
            sep_cfg = SeparationSettings(
                model_name=sep_cfg.model_name,
                run_mode="full",
                merge_guitar_other=sep_cfg.merge_guitar_other,
                transcribe_drums=self.drums_cb.isChecked(),
            )
        tx_cfg = self._current_tx_settings()

        existing_stems = None
        existing_bpm = 120.0
        if mode == "retranscribe" and self._last_result is not None:
            existing_stems = {k: v.wav_path for k, v in self._last_result.stems.items()}
            existing_bpm = self._last_result.bpm

        self._set_running_state(True)
        self.progress_bar.setValue(0)
        self._append_log(
            f"Starting {'re-transcription' if mode == 'retranscribe' else sep_cfg.run_mode}..."
        )

        self._worker = PipelineWorker(
            mode=mode,
            input_audio=input_path,
            output_dir=output_dir,
            sep_settings=sep_cfg,
            tx_settings=tx_cfg,
            existing_stems=existing_stems,
            existing_bpm=existing_bpm,
        )
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker_thread = threading.Thread(target=self._worker.run, daemon=True)
        self._worker_thread.start()

    def _cancel_pipeline(self) -> None:
        if self._worker is not None:
            self._worker.cancel_event.set()
            self.status_lbl.setText("Cancelling...")
            self.cancel_btn.setEnabled(False)

    def _set_running_state(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.retranscribe_btn.setEnabled((not running) and self._last_result is not None)
        self.cancel_btn.setEnabled(running)

    def _cleanup_worker(self) -> None:
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    @QtCore.Slot(float, str)
    def _on_worker_progress(self, frac: float, msg: str) -> None:
        self.progress_bar.setValue(int(max(0, min(100, round(frac * 100)))))
        self.status_lbl.setText(msg)
        self._append_log(msg)

    @QtCore.Slot(object)
    def _on_worker_finished(self, result: PipelineResult) -> None:
        self._cleanup_worker()
        self._last_result = result
        self._set_running_state(False)
        self.progress_bar.setValue(100)
        self._populate_results(result)
        self._refresh_saved_projects()
        self._append_log(f"Finished! Output saved to {result.output_dir}")

    @QtCore.Slot(str)
    def _on_worker_failed(self, err: str) -> None:
        self._cleanup_worker()
        self._set_running_state(False)
        self.status_lbl.setText(f"Error: {err}")
        self._append_log(f"ERROR: {err}")
        QtWidgets.QMessageBox.critical(self, "Processing Error", err)

    @QtCore.Slot()
    def _on_worker_cancelled(self) -> None:
        self._cleanup_worker()
        self._set_running_state(False)
        self.status_lbl.setText("Cancelled by user.")
        self._append_log("Cancelled by user.")

    # ------------------------------------------------------------------ Batch / Album Queue

    def _batch_add_files(self) -> None:
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Album / Batch Audio Files",
            str(Path.home()),
            "Audio Files (*.mp3 *.wav *.flac *.m4a *.ogg *.aac *.wma *.opus);;All Files (*.*)",
        )
        if files:
            self._queue_files([Path(f) for f in files])

    def _batch_add_album(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Album Folder", str(Path.home())
        )
        if folder:
            self._queue_album_folder(Path(folder))

    def _queue_album_folder(self, folder: Path) -> None:
        tracks = sorted(
            (p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS),
            key=_natural_sort_key,
        )
        if not tracks:
            QtWidgets.QMessageBox.information(self, "No Audio Found", f"No audio files found in:\n{folder}")
            return
        self.batch_name_edit.setText(folder.name)
        self._queue_files(tracks)

    def _queue_files(self, paths: list[Path]) -> None:
        album_name = self.batch_name_edit.text().strip() or "Batch"
        base_out = resolve_documents_output_root() / album_name
        existing_sources = {src for src, _ in self._batch_items}
        for p in paths:
            if p in existing_sources:
                continue
            out_dir = base_out / p.stem
            row = self.batch_table.rowCount()
            self.batch_table.insertRow(row)
            self.batch_table.setItem(row, 0, QtWidgets.QTableWidgetItem(p.name))
            self.batch_table.setItem(row, 1, QtWidgets.QTableWidgetItem("Queued"))
            self.batch_table.setItem(row, 2, QtWidgets.QTableWidgetItem(str(p)))
            self.batch_table.setItem(row, 3, QtWidgets.QTableWidgetItem(str(out_dir)))
            self._batch_items.append((p, out_dir))
        self.batch_status_lbl.setText(f"{len(self._batch_items)} track(s) queued.")

    def _batch_clear(self) -> None:
        if self._batch_thread is not None:
            return
        self._batch_items.clear()
        self._batch_results.clear()
        self.batch_table.setRowCount(0)
        self.batch_progress.setValue(0)
        self.batch_status_lbl.setText("Queue cleared.")

    def _start_batch(self) -> None:
        if self._batch_thread is not None or self._worker_thread is not None:
            return
        if not self._batch_items:
            QtWidgets.QMessageBox.information(self, "Empty Queue", "Add songs or an album folder first.")
            return

        album_name = self.batch_name_edit.text().strip() or "Batch"
        base_out = resolve_documents_output_root() / album_name
        updated_items: list[tuple[Path, Path]] = []
        for idx, (src, _) in enumerate(self._batch_items):
            out_dir = base_out / src.stem
            updated_items.append((src, out_dir))
            self.batch_table.setItem(idx, 1, QtWidgets.QTableWidgetItem("Queued"))
            self.batch_table.setItem(idx, 3, QtWidgets.QTableWidgetItem(str(out_dir)))
        self._batch_items = updated_items
        self._batch_results.clear()

        self.batch_run_btn.setEnabled(False)
        self.batch_cancel_btn.setEnabled(True)
        self.run_btn.setEnabled(False)
        self.batch_progress.setValue(0)

        self._batch_worker = BatchWorker(
            items=list(self._batch_items),
            sep_settings=self._current_sep_settings(),
            tx_settings=self._current_tx_settings(),
        )
        self._batch_worker.track_started.connect(self._on_batch_track_started)
        self._batch_worker.track_progress.connect(self._on_batch_track_progress)
        self._batch_worker.track_done.connect(self._on_batch_track_done)
        self._batch_worker.track_failed.connect(self._on_batch_track_failed)
        self._batch_worker.batch_finished.connect(self._on_batch_finished)
        self._batch_thread = threading.Thread(target=self._batch_worker.run, daemon=True)
        self._batch_thread.start()

    def _cancel_batch(self) -> None:
        if self._batch_worker is not None:
            self._batch_worker.cancel_event.set()
            self.batch_status_lbl.setText("Cancelling batch after current step...")
            self.batch_cancel_btn.setEnabled(False)

    @QtCore.Slot(int, str)
    def _on_batch_track_started(self, idx: int, name: str) -> None:
        self.batch_table.setItem(idx, 1, QtWidgets.QTableWidgetItem("Running..."))
        msg = f"Track {idx + 1}/{len(self._batch_items)}: {name}"
        self.batch_status_lbl.setText(msg)
        self._append_log(f"[Batch] Starting {msg}")

    @QtCore.Slot(int, float, str)
    def _on_batch_track_progress(self, idx: int, frac: float, msg: str) -> None:
        total = max(1, len(self._batch_items))
        overall = ((idx + frac) / total) * 100.0
        self.batch_progress.setValue(int(max(0, min(100, round(overall)))))
        self.batch_table.setItem(idx, 1, QtWidgets.QTableWidgetItem(f"{int(frac * 100)}%"))
        self.batch_status_lbl.setText(f"Track {idx + 1}/{total}: {msg}")

    @QtCore.Slot(int, object)
    def _on_batch_track_done(self, idx: int, res: PipelineResult) -> None:
        self._batch_results[idx] = res
        self.batch_table.setItem(idx, 1, QtWidgets.QTableWidgetItem("Done"))
        self._last_result = res
        self._populate_results(res)
        self._refresh_saved_projects()

    @QtCore.Slot(int, str)
    def _on_batch_track_failed(self, idx: int, err: str) -> None:
        self.batch_table.setItem(idx, 1, QtWidgets.QTableWidgetItem(f"Error: {err}"))
        self._append_log(f"[Batch ERROR] Row {idx + 1}: {err}")

    @QtCore.Slot(bool)
    def _on_batch_finished(self, cancelled: bool) -> None:
        if self._batch_thread is not None:
            self._batch_thread.join(timeout=2.0)
            self._batch_thread = None
        if self._batch_worker is not None:
            self._batch_worker.deleteLater()
            self._batch_worker = None
        self.batch_run_btn.setEnabled(True)
        self.batch_cancel_btn.setEnabled(False)
        self.run_btn.setEnabled(True)
        if not cancelled:
            self.batch_progress.setValue(100)
            self.batch_status_lbl.setText(
                f"Batch complete! Processed {len(self._batch_results)}/{len(self._batch_items)} tracks."
            )
        else:
            self.batch_status_lbl.setText("Batch cancelled.")

    def _on_batch_row_double_click(self, row: int, _col: int) -> None:
        res = self._batch_results.get(row)
        if res is not None:
            self._last_result = res
            self.retranscribe_btn.setEnabled(True)
            self._populate_results(res)
            self.tabs.setCurrentIndex(0)

    # ------------------------------------------------------------------ Populate Results

    def _populate_results(self, res: PipelineResult) -> None:
        self.summary_lbl.setText(
            f"{res.input_audio.name}  •  Est. Tempo: {res.bpm:.0f} BPM  •  Key: {res.key_signature}"
        )
        self.open_folder_btn.setEnabled(True)
        self.open_stems_btn.setEnabled((res.output_dir / "stems").is_dir())
        self.open_full_pdf_btn.setEnabled(res.full_pdf_path is not None and res.full_pdf_path.is_file())
        self.open_full_xml_btn.setEnabled(res.full_musicxml_path is not None and res.full_musicxml_path.is_file())

        self.stems_table.setRowCount(0)
        self._score_map.clear()
        self.score_combo.blockSignals(True)
        self.score_combo.clear()

        if res.full_musicxml_path and res.full_musicxml_path.is_file():
            self._score_map["Full Score"] = (res.full_musicxml_path, res.full_pdf_path)
            self.score_combo.addItem("Full Score")

        for name, stem in res.stems.items():
            row = self.stems_table.rowCount()
            self.stems_table.insertRow(row)

            label = name.replace("+", " + ").title()
            self.stems_table.setItem(row, 0, QtWidgets.QTableWidgetItem(label))
            notes_txt = str(stem.note_count) if stem.midi_path else "—"
            self.stems_table.setItem(row, 1, QtWidgets.QTableWidgetItem(notes_txt))

            play_btn = QtWidgets.QPushButton("Play WAV")
            play_btn.clicked.connect(lambda _=False, p=stem.wav_path, l=label: self._play_wav(p, l))
            self.stems_table.setCellWidget(row, 2, play_btn)

            save_wav_btn = QtWidgets.QPushButton("Save WAV...")
            save_wav_btn.clicked.connect(lambda _=False, p=stem.wav_path, l=label: self._save_wav_as(p, l))
            self.stems_table.setCellWidget(row, 3, save_wav_btn)

            score_btn = QtWidgets.QPushButton("View Score")
            score_btn.setEnabled(stem.musicxml_path is not None)
            score_btn.clicked.connect(lambda _=False, l=label: self._jump_to_score(l))
            self.stems_table.setCellWidget(row, 4, score_btn)

            midi_btn = QtWidgets.QPushButton("Open MIDI")
            midi_btn.setEnabled(stem.midi_path is not None)
            midi_btn.clicked.connect(lambda _=False, p=stem.midi_path: self._open_file(p))
            self.stems_table.setCellWidget(row, 5, midi_btn)

            if stem.musicxml_path and stem.musicxml_path.is_file():
                self._score_map[label] = (stem.musicxml_path, stem.pdf_path)
                self.score_combo.addItem(label)

        self.score_combo.blockSignals(False)
        if self.score_combo.count() > 0:
            self.score_combo.setCurrentIndex(0)
            self._load_selected_score(self.score_combo.currentText())

    # ------------------------------------------------------------------ Audio Player

    def _play_wav(self, wav_path: Path, label: str) -> None:
        self._player.stop()
        self._player.setSource(QtCore.QUrl.fromLocalFile(str(wav_path)))
        self._player.play()
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.now_playing_lbl.setText(f"Playing: {label} ({wav_path.name})")

    def _toggle_play(self) -> None:
        if self._player.playbackState() == QtMultimedia.QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self._player.play()

    def _stop_play(self) -> None:
        self._player.stop()

    def _finish_seek(self) -> None:
        self._seeking = False
        self._player.setPosition(self.seek_slider.value())

    def _on_player_pos(self, pos_ms: int) -> None:
        if not self._seeking:
            self.seek_slider.setValue(pos_ms)
        self._update_time_label(pos_ms, self._player.duration())

    def _on_player_dur(self, dur_ms: int) -> None:
        self.seek_slider.setRange(0, dur_ms)
        self._update_time_label(self._player.position(), dur_ms)

    def _on_player_state(self, state: QtMultimedia.QMediaPlayer.PlaybackState) -> None:
        self.play_btn.setText(
            "Pause" if state == QtMultimedia.QMediaPlayer.PlaybackState.PlayingState else "Play"
        )

    def _update_time_label(self, pos_ms: int, dur_ms: int) -> None:
        def _fmt(ms: int) -> str:
            sec = max(0, ms // 1000)
            return f"{sec // 60:02d}:{sec % 60:02d}"

        self.time_lbl.setText(f"{_fmt(pos_ms)} / {_fmt(dur_ms)}")

    # ------------------------------------------------------------------ Sheet Music Preview

    def _jump_to_score(self, label: str) -> None:
        idx = self.score_combo.findText(label)
        if idx >= 0:
            self.score_combo.setCurrentIndex(idx)
            self.tabs.setCurrentIndex(1)

    def _load_selected_score(self, label: str) -> None:
        entry = self._score_map.get(label)
        if not entry:
            return
        xml_path, pdf_path = entry
        try:
            from stemscribe.engraver import render_musicxml_to_svgs

            self._current_svgs = render_musicxml_to_svgs(xml_path, scale=42)
            self._current_page = 0
            self._render_current_svg()
            self.export_pdf_btn.setEnabled(pdf_path is not None and pdf_path.is_file())
        except Exception as exc:
            self._append_log(f"Preview render error: {exc}")

    def _change_page(self, delta: int) -> None:
        if not self._current_svgs:
            return
        new_page = max(0, min(len(self._current_svgs) - 1, self._current_page + delta))
        if new_page != self._current_page:
            self._current_page = new_page
            self._render_current_svg()

    def _set_zoom(self, zoom: float) -> None:
        self._svg_zoom = max(0.4, min(2.5, zoom))
        self._render_current_svg()

    def _render_current_svg(self) -> None:
        if not self._current_svgs:
            self.page_lbl.setText("Page 0 / 0")
            return
        svg = self._current_svgs[self._current_page]
        self.svg_widget.load(svg.encode("utf-8"))
        base_size = self.svg_widget.renderer().defaultSize()
        if base_size.isValid():
            self.svg_widget.resize(
                int(base_size.width() * self._svg_zoom),
                int(base_size.height() * self._svg_zoom),
            )
        self.page_lbl.setText(f"Page {self._current_page + 1} / {len(self._current_svgs)}")
        self.prev_page_btn.setEnabled(self._current_page > 0)
        self.next_page_btn.setEnabled(self._current_page + 1 < len(self._current_svgs))

    def _save_pdf_as(self) -> None:
        label = self.score_combo.currentText()
        entry = self._score_map.get(label)
        if not entry or not entry[1]:
            return
        src_pdf = entry[1]
        dest, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Sheet Music PDF",
            str(resolve_documents_output_root() / f"{label}.pdf"),
            "PDF Files (*.pdf)",
        )
        if dest:
            shutil.copy2(src_pdf, dest)
            self._append_log(f"Exported PDF: {dest}")

    # ------------------------------------------------------------------ Helpers

    def _open_output_folder(self) -> None:
        if self._last_result:
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(self._last_result.output_dir))
            )

    def _open_stems_folder(self) -> None:
        if self._last_result:
            stems_dir = self._last_result.output_dir / "stems"
            if not stems_dir.is_dir():
                stems_dir = self._last_result.output_dir
            if stems_dir.is_dir():
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(stems_dir)))

    def _save_wav_as(self, src_wav: Path, label: str) -> None:
        if not src_wav.is_file():
            return
        dest, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            f"Save {label} Audio",
            str(resolve_documents_output_root() / src_wav.name),
            "WAV Audio (*.wav)",
        )
        if dest:
            shutil.copy2(src_wav, dest)
            self._append_log(f"Saved stem audio: {dest}")

    def _open_full_pdf(self) -> None:
        if self._last_result and self._last_result.full_pdf_path:
            self._open_file(self._last_result.full_pdf_path)

    def _open_full_xml(self) -> None:
        if self._last_result and self._last_result.full_musicxml_path:
            self._open_file(self._last_result.full_musicxml_path)

    @staticmethod
    def _open_file(path: Path | None) -> None:
        if path and path.exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def _append_log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{stamp}] {msg}")

    @staticmethod
    def _make_checker_icon() -> QtGui.QIcon:
        """Create a crisp 2x2 #000000 / #ffff5e app icon matching marwans200's avatar."""
        pm = QtGui.QPixmap(64, 64)
        pm.fill(QtGui.QColor("#000000"))
        painter = QtGui.QPainter(pm)
        yellow = QtGui.QColor("#ffff5e")
        painter.fillRect(32, 0, 32, 32, yellow)
        painter.fillRect(0, 32, 32, 32, yellow)
        painter.end()
        return QtGui.QIcon(pm)
