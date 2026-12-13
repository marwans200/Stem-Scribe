"""Native PySide6 desktop GUI for StemScribe."""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtMultimedia, QtNetwork, QtSvgWidgets, QtWidgets  # noqa: F401

from stemscribe import __app_name__, __version__
from stemscribe.models import (
    PRESET_PROFILES,
    PipelineResult,
    SeparationSettings,
    TranscriptionSettings,
)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma", ".opus"}

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #13161c;
    color: #e6eaf2;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #1a1e27;
    border: 1px solid #2b3240;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #b8c4d9;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QLineEdit, QComboBox, QPlainTextEdit, QTableWidget {
    background-color: #101319;
    border: 1px solid #2e3646;
    border-radius: 6px;
    padding: 6px 8px;
    color: #e6eaf2;
    selection-background-color: #3b6fd8;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QPushButton {
    background-color: #252b38;
    border: 1px solid #363f52;
    border-radius: 6px;
    padding: 7px 12px;
    color: #e6eaf2;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2f3748;
    border-color: #4b5873;
}
QPushButton:disabled {
    background-color: #1a1e26;
    color: #636d80;
    border-color: #232834;
}
QPushButton#primaryBtn {
    background-color: #3b76f6;
    border-color: #4b83ff;
    color: #ffffff;
    font-weight: 600;
    padding: 10px 14px;
}
QPushButton#primaryBtn:hover {
    background-color: #4d83f7;
}
QPushButton#primaryBtn:disabled {
    background-color: #233863;
    color: #8898ba;
    border-color: #233863;
}
QPushButton#dangerBtn {
    background-color: #5b252c;
    border-color: #7d323b;
}
QPushButton#dangerBtn:hover {
    background-color: #702d35;
}
QTabWidget::pane {
    border: 1px solid #2b3240;
    border-radius: 8px;
    background-color: #171b23;
    top: -1px;
}
QTabBar::tab {
    background-color: #1a1e27;
    border: 1px solid #2b3240;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 16px;
    margin-right: 4px;
    color: #9ba7bd;
}
QTabBar::tab:selected {
    background-color: #171b23;
    color: #ffffff;
    font-weight: 600;
}
QProgressBar {
    background-color: #101319;
    border: 1px solid #2b3240;
    border-radius: 6px;
    text-align: center;
    height: 18px;
    color: #ffffff;
}
QProgressBar::chunk {
    background-color: #3b76f6;
    border-radius: 5px;
}
QHeaderView::section {
    background-color: #1e232e;
    color: #b8c4d9;
    border: none;
    border-bottom: 1px solid #2b3240;
    padding: 6px;
    font-weight: 600;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #28303f;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #4b83ff;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
"""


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

    @QtCore.Slot()
    def run(self) -> None:
        def _cb(frac: float, msg: str) -> None:
            self.progress.emit(frac, msg)

        try:
            self.progress.emit(0.01, "Loading ML audio & engraving engines...")
            from stemscribe.pipeline import run_full_pipeline, transcribe_existing_stems
            from stemscribe.separator import SeparationCancelled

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
                import logging
                import traceback

                logging.error("Pipeline error:\n%s", traceback.format_exc())
                self.failed.emit(f"{type(exc).__name__}: {exc}")


class StemScribeWindow(QtWidgets.QMainWindow):
    """Main desktop window for StemScribe."""

    def __init__(self, initial_audio: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"{__app_name__} v{__version__} — Local Stem Separator & Sheet Music")
        self.resize(1220, 790)
        self.setAcceptDrops(True)

        self._worker_thread: threading.Thread | None = None
        self._worker: PipelineWorker | None = None
        self._last_result: PipelineResult | None = None
        self._current_svgs: list[str] = []
        self._current_page: int = 0
        self._svg_zoom: float = 1.0
        self._score_map: dict[str, tuple[Path, Path | None]] = {}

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
        self.setStyleSheet(DARK_STYLESHEET)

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

        # Left sidebar inside scroll area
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

        # Right workspace tabs
        self.tabs = QtWidgets.QTabWidget()
        self._build_stems_tab()
        self._build_score_tab()
        self._build_logs_tab()

        splitter.addWidget(left_scroll)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _build_io_group(self, parent_layout: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("1. Song && Output Folder (Drag && Drop Audio)")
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
        self.output_edit.setPlaceholderText("Auto-created folder next to song")
        browse_out = QtWidgets.QPushButton("Folder...")
        browse_out.clicked.connect(self._browse_output)
        row2.addWidget(self.output_edit, 1)
        row2.addWidget(browse_out)
        lay.addLayout(row2)

        parent_layout.addWidget(box)

    def _build_separation_group(self, parent_layout: QtWidgets.QVBoxLayout) -> None:
        box = QtWidgets.QGroupBox("2. Instrument Separation (Demucs Local ML)")
        lay = QtWidgets.QVBoxLayout(box)

        model_row = QtWidgets.QHBoxLayout()
        model_row.addWidget(QtWidgets.QLabel("Model:"))
        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.addItem("htdemucs_6s (6 Stems: +Guitar, Piano)", "htdemucs_6s")
        self.model_combo.addItem("htdemucs (4 Stems: Faster on CPU)", "htdemucs")
        self.model_combo.addItem("htdemucs_ft (4 Stems: Highest Quality)", "htdemucs_ft")
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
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
        box = QtWidgets.QGroupBox("3. Transcription && Distortion Cleanup")
        lay = QtWidgets.QVBoxLayout(box)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("Profile:"))
        self.preset_combo = QtWidgets.QComboBox()
        for name in PRESET_PROFILES:
            self.preset_combo.addItem(name)
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        preset_row.addWidget(self.preset_combo, 1)
        lay.addLayout(preset_row)

        # Custom parameter controls (disabled when "Auto" is selected)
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

        parent_layout.addWidget(box)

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

        self.run_btn = QtWidgets.QPushButton("Separate && Create Sheet Music")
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

        self.status_lbl = QtWidgets.QLabel("Ready. Drop a song to begin.")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("color: #9ba7bd;")
        lay.addWidget(self.status_lbl)

        parent_layout.addWidget(box)

    def _build_stems_tab(self) -> None:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        # Summary header
        self.summary_lbl = QtWidgets.QLabel("No song processed yet.")
        self.summary_lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #dbe4f3;")
        lay.addWidget(self.summary_lbl)

        # Native audio player bar
        player_box = QtWidgets.QGroupBox("Stem Audio Player")
        p_lay = QtWidgets.QVBoxLayout(player_box)
        ctrl_row = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_play)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_play)
        self.now_playing_lbl = QtWidgets.QLabel("Select a stem below to listen")
        self.now_playing_lbl.setStyleSheet("color: #9ba7bd;")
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

        # Stems table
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

        # Output quick actions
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
        self.score_scroll.setStyleSheet("background-color: #202530; border-radius: 8px;")
        self.svg_widget = QtSvgWidgets.QSvgWidget()
        self.svg_widget.setStyleSheet("background-color: #ffffff;")
        self.score_scroll.setWidget(self.svg_widget)
        lay.addWidget(self.score_scroll, 1)

        self.tabs.addTab(tab, "Sheet Music Preview")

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
                if Path(url.toLocalFile()).suffix.lower() in AUDIO_EXTENSIONS:
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
                self._set_input_audio(p)
                break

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
            self, "Select Output Folder", self.output_edit.text() or str(Path.home())
        )
        if folder:
            self.output_edit.setText(folder)

    def _set_input_audio(self, path: Path) -> None:
        self.input_edit.setText(str(path))
        default_out = path.parent / f"StemScribe_{path.stem}"
        self.output_edit.setText(str(default_out))
        self._last_result = None
        self.retranscribe_btn.setEnabled(False)
        self._append_log(f"Loaded audio: {path}")

    def _on_model_changed(self) -> None:
        is_6s = self.model_combo.currentData() == "htdemucs_6s"
        self.merge_guitar_cb.setEnabled(is_6s)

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

    # ------------------------------------------------------------------ Pipeline execution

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
        if self._worker_thread is not None:
            return

        in_text = self.input_edit.text().strip()
        if not in_text:
            QtWidgets.QMessageBox.warning(self, "No Audio Selected", "Please choose an audio file first.")
            return
        input_path = Path(in_text)
        if not input_path.is_file():
            QtWidgets.QMessageBox.warning(self, "File Not Found", f"Cannot find file:\n{input_path}")
            return

        out_text = self.output_edit.text().strip()
        output_dir = Path(out_text) if out_text else (input_path.parent / f"StemScribe_{input_path.stem}")
        self.output_edit.setText(str(output_dir))

        sep_cfg = SeparationSettings(
            model_name=self.model_combo.currentData(),
            merge_guitar_other=self.merge_guitar_cb.isChecked() and self.merge_guitar_cb.isEnabled(),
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
        self._append_log(f"Starting {'re-transcription' if mode == 'retranscribe' else 'separation + transcription'}...")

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
        if state == QtMultimedia.QMediaPlayer.PlaybackState.PlayingState:
            self.play_btn.setText("Pause")
        else:
            self.play_btn.setText("Play")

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
            str(Path.home() / f"{label}.pdf"),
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
            if stems_dir.is_dir():
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(stems_dir)))

    def _save_wav_as(self, src_wav: Path, label: str) -> None:
        if not src_wav.is_file():
            return
        dest, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            f"Save {label} Audio",
            str(Path.home() / src_wav.name),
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
