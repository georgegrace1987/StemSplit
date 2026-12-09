import re
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import soundcard as sc
import soundfile as sf
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from .audio import (
    AnalysisWorker, CaptureWorker, FAMILY_LABELS, FFT_SIZE, SeparationWorker, STEMS, StemLoadWorker, spectrum,
)
from .player import StemPlayer


STYLE = """
QWidget { background: #f7f5fb; color: #302f43; font-family: "Segoe UI"; font-size: 12px; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #cfc7e3; border-radius: 5px; min-height: 30px; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle:horizontal { background: #cfc7e3; border-radius: 5px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QToolTip { background: #302f43; color: white; border: none; padding: 4px; }
QFrame#card { background: #ffffff; border: 1px solid #ebe8f1; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#title { font-size: 20px; font-weight: 700; color: #383151; }
QLabel#subtitle, QLabel#hint { color: #777188; }
QLabel#section { font-size: 13px; font-weight: 700; }
QPushButton { background: #e9e3f7; border: none; border-radius: 6px; padding: 6px 10px; font-weight: 600; }
QPushButton:hover { background: #dbd0f0; }
QPushButton:disabled { background: #efedf2; color: #aaa5b1; }
QPushButton#primary { background: #8774b9; color: white; }
QPushButton#primary:hover { background: #7562a7; }
QPushButton#primary:disabled { background: #d3ccdf; color: #f6f5f8; }
QComboBox { background: #f8f6fb; border: 1px solid #e6e1ed; border-radius: 6px; padding: 5px 8px; }
QCheckBox { spacing: 7px; }
QCheckBox::indicator { width: 15px; height: 15px; }
"""
BASE_SIZE = (1020, 800)
FREQ_TICKS = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
MINI_TICKS = (100, 1000, 10000)
DB_FLOOR, DB_CEIL = -120.0, 0.0


def style_plot(plot: pg.PlotWidget, ticks: tuple[int, ...]) -> None:
    """Fixed log-frequency view; the line can never leave the plotted area."""
    plot.setLogMode(x=True, y=False)
    plot.showGrid(x=True, y=True, alpha=0.2)
    plot.setMouseEnabled(x=False, y=False)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    view = plot.getPlotItem().getViewBox()
    view.setLimits(xMin=np.log10(20), xMax=np.log10(20000), yMin=DB_FLOOR - 5, yMax=DB_CEIL + 5)
    view.disableAutoRange()
    plot.setYRange(DB_FLOOR - 5, DB_CEIL + 5, padding=0)
    plot.setXRange(np.log10(20), np.log10(20000), padding=0)
    plot.getAxis("bottom").setTicks([[(float(np.log10(f)), f"{f / 1000:g}k" if f >= 1000 else str(f))
                                      for f in ticks]])
    for name in ("bottom", "left"):
        axis = plot.getAxis(name)
        axis.setPen(pg.mkPen("#302f43"))
        axis.setTextPen(pg.mkPen("#302f43"))


def smooth_spectrum(frequencies: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average power into 1/3-octave-wide bands on a log grid so dense high-frequency bins don't jitter."""
    centers = np.geomspace(20, 20000, 240)
    power = np.concatenate(([0.0], np.cumsum(10 ** (levels / 10))))
    low = np.searchsorted(frequencies, centers * 2 ** (-1 / 6))
    high = np.searchsorted(frequencies, centers * 2 ** (1 / 6), side="right")
    count = high - low
    averaged = 10 * np.log10(np.maximum((power[high] - power[low]) / np.maximum(count, 1), 1e-12))
    return centers, np.where(count > 0, averaged, np.interp(centers, frequencies, levels))


def level_range(levels: np.ndarray) -> tuple[float, float]:
    """Round the visible dB range outward from the data, never beyond the fixed limits."""
    top = min(np.ceil((levels.max() + 10) / 10) * 10, DB_CEIL)
    bottom = max(np.floor((np.percentile(levels, 2) - 5) / 10) * 10, DB_FLOOR)
    return float(bottom if top - bottom >= 40 else max(top - 40, DB_FLOOR)), float(top)


def set_db_range(plot: pg.PlotWidget, bottom: float, top: float) -> None:
    view = plot.getPlotItem().getViewBox()
    view.setLimits(yMin=bottom, yMax=top)
    plot.setYRange(bottom, top, padding=0)


def format_time(seconds: float, long: bool = False) -> str:
    seconds = int(seconds)
    if long:
        return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
    return f"{seconds // 60}:{seconds % 60:02d}"


def format_elapsed(elapsed: float, total: float) -> str:
    long = total >= 3600
    return f"{format_time(elapsed, long)} / {format_time(total, long)}"


def scaled_style(scale: float) -> str:
    return re.sub(r"(\d+)px", lambda m: f"{max(1, round(int(m.group(1)) * scale))}px", STYLE)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("StemSplit")
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(BASE_SIZE[0], int(screen.width() * 0.9)), min(BASE_SIZE[1], int(screen.height() * 0.9)))
        self.setMinimumSize(420, 360)
        self.scale = 0.0
        self.scale_timer = QTimer(self)
        self.scale_timer.setSingleShot(True)
        self.scale_timer.setInterval(150)
        self.scale_timer.timeout.connect(self.apply_scale)
        self.source: Path | None = None
        self.source_duration = 0.0
        self.stem_paths: dict[str, Path] = {}
        self.worker: AnalysisWorker | CaptureWorker | SeparationWorker | StemLoadWorker | None = None
        self.pending_stems = False
        self.player = StemPlayer()
        self.player.state_changed.connect(self.update_playback_controls)
        self.player.failed.connect(self.show_error)
        self.source_player = StemPlayer()
        self.source_player.state_changed.connect(self.update_playback_controls)
        self.source_player.failed.connect(self.show_error)
        self.clock = QTimer(self)
        self.clock.setInterval(250)
        self.clock.timeout.connect(self.update_playback_controls)
        self.clock.start()
        self.live_timer = QTimer(self)
        self.live_timer.setInterval(40)
        self.live_timer.timeout.connect(self.update_live_spectrum)
        self.live_timer.start()
        self.last_spectrum: tuple[np.ndarray, np.ndarray] | None = None
        self.live_levels: np.ndarray | None = None
        self.db_ranges: dict[pg.PlotWidget, tuple[float, float]] = {}
        self.live_shown = False
        self._build_ui()
        self.scale = 0.0
        self.apply_scale()
        self.refresh_devices()
        self.update_controls()

    def apply_scale(self) -> None:
        scale = min(self.width() / BASE_SIZE[0], self.height() / BASE_SIZE[1])
        scale = round(max(0.8, min(scale, 1.5)) * 10) / 10
        if scale == self.scale:
            return
        self.scale = scale
        self.setStyleSheet(scaled_style(scale))
        if hasattr(self, "plot"):
            font = QFont("Segoe UI")
            font.setPixelSize(max(10, round(12 * scale)))
            for name in ("bottom", "left"):
                self.plot.getAxis(name).setTickFont(font)
                self.plot.getAxis(name).setStyle(tickTextOffset=round(6 * scale))
            self.plot.setMinimumHeight(round(80 * scale))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.scale_timer.start()

    @staticmethod
    def card() -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)
        return frame, layout

    def icon(self, pixmap: QStyle.StandardPixmap) -> QIcon:
        return self.style().standardIcon(pixmap)

    @staticmethod
    def record_icon() -> QIcon:
        pixmap = QPixmap(32, 32)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#d93a4a"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(5, 5, 22, 22)
        painter.end()
        return QIcon(pixmap)

    @staticmethod
    def tool_button(text: str, icon: QIcon, tip: str) -> QPushButton:
        button = QPushButton(icon, text)
        button.setToolTip(tip)
        button.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        return button

    @staticmethod
    def label(text: str, name: str = "") -> QLabel:
        label = QLabel(text)
        label.setObjectName(name)
        label.setWordWrap(True)
        return label

    def transport_row(self, player: StemPlayer, source_row: bool) -> QHBoxLayout:
        row = QHBoxLayout()
        rewind = self.tool_button("", self.icon(QStyle.StandardPixmap.SP_MediaSkipBackward), "Rewind")
        rewind.clicked.connect(player.rewind)
        play = self.tool_button("", self.icon(QStyle.StandardPixmap.SP_MediaPlay), "Play")
        play.setObjectName("primary")
        play.clicked.connect(self.play_source if source_row else self.play_stems)
        pause = self.tool_button("", self.icon(QStyle.StandardPixmap.SP_MediaPause), "Pause")
        pause.clicked.connect(player.pause)
        for button in (rewind, play, pause):
            row.addWidget(button)
        time_label = self.label("0:00 / 0:00", "hint")
        row.addWidget(time_label)
        row.addStretch()
        self.transports.append((player, source_row, rewind, play, pause, time_label))
        return row

    def play_stems(self) -> None:
        self.source_player.pause()
        self.player.play()

    def play_source(self) -> None:
        if self.source is None:
            return
        if not self.source_player.loaded:
            try:
                samples, rate = sf.read(str(self.source), dtype="float32", always_2d=True)
            except Exception as exc:
                self.show_error(f"Could not load audio for playback: {exc}")
                return
            if samples.shape[1] == 1:
                samples = np.repeat(samples, 2, axis=1)
            self.source_player.load({"source": np.ascontiguousarray(samples[:, :2])}, rate)
        self.player.pause()
        self.source_player.play()

    def _build_ui(self) -> None:
        self.transports: list[tuple] = []
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 12, 18, 12)
        root.setSpacing(8)
        header = QHBoxLayout()
        header.addWidget(self.label("StemSplit", "title"))
        header.addWidget(self.label("Make space for every layer.", "subtitle"), 1)
        root.addLayout(header)

        source_card, source_layout = self.card()
        source_layout.addWidget(self.label("1 · Source", "section"))
        row = QHBoxLayout()
        self.devices = QComboBox()
        row.addWidget(self.devices, 1)
        self.refresh_button = self.tool_button("Refresh", self.icon(QStyle.StandardPixmap.SP_BrowserReload), "Refresh devices")
        self.refresh_button.clicked.connect(self.refresh_devices)
        row.addWidget(self.refresh_button)
        source_layout.addLayout(row)
        row = QHBoxLayout()
        self.record_button = self.tool_button("Record", self.record_icon(), "Record system audio")
        self.record_button.clicked.connect(self.start_recording)
        self.stop_button = self.tool_button("Stop", self.icon(QStyle.StandardPixmap.SP_MediaStop), "Stop recording")
        self.stop_button.clicked.connect(self.stop_recording)
        self.open_button = self.tool_button("Open", self.icon(QStyle.StandardPixmap.SP_DirOpenIcon), "Open audio file")
        self.open_button.clicked.connect(self.open_audio)
        for button in (self.record_button, self.stop_button, self.open_button):
            row.addWidget(button)
        row.addStretch()
        source_layout.addLayout(row)
        self.source_label = self.label("No audio selected", "hint")
        self.source_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        source_layout.addWidget(self.source_label)
        root.addWidget(source_card)

        graph_card, graph_layout = self.card()
        row = QHBoxLayout()
        row.addWidget(self.label("2 · Spectrum", "section"))
        row.addStretch()
        self.graph_source = QComboBox()
        self.graph_source.addItem("Mix", "mix")
        self.graph_source.currentIndexChanged.connect(self.graph_selection_changed)
        row.addWidget(self.graph_source)
        graph_layout.addLayout(row)
        self.plot = pg.PlotWidget(background="#ffffff")
        self.plot.setMinimumHeight(80)
        label_style = {"color": "#302f43", "font-size": "9pt"}
        self.plot.setLabel("bottom", "Frequency (Hz)", **label_style)
        self.plot.setLabel("left", "Level (dBFS)", **label_style)
        style_plot(self.plot, FREQ_TICKS)
        self.curve = self.plot.plot(pen=pg.mkPen("#aa93d1", width=2))
        self.curve.setClipToView(True)
        graph_layout.addWidget(self.plot, 1)
        graph_layout.addLayout(self.transport_row(self.source_player, True))
        graph_layout.addWidget(self.label("Average spectrum, live while recording", "hint"))
        root.addWidget(graph_card, 2)

        split_card, split_layout = self.card()
        split_layout.addWidget(self.label("3 · Stems", "section"))
        row = QHBoxLayout()
        self.checkboxes: dict[str, QCheckBox] = {}
        for stem in STEMS:
            checkbox = QCheckBox(FAMILY_LABELS[stem].split(" (")[0].split(" /")[0] if stem != "residual" else "Other")
            checkbox.setChecked(True)
            checkbox.stateChanged.connect(self.update_controls)
            self.checkboxes[stem] = checkbox
            row.addWidget(checkbox)
        row.addStretch()
        self.split_button = self.tool_button("Separate", self.icon(QStyle.StandardPixmap.SP_DialogSaveButton), "Separate and save selected stems")
        self.split_button.setObjectName("primary")
        self.split_button.clicked.connect(self.start_separation)
        row.addWidget(self.split_button)
        split_layout.addLayout(row)
        info = self.label("Demucs splits six sources into instrument families.", "hint")
        info.setToolTip(
            "Wind, bowed strings and electronic instruments cannot be isolated individually; they remain "
            "in the last group and are only identified by an estimated tag report.")
        split_layout.addWidget(info)
        self.output_label = self.label("No stems exported yet.", "hint")
        self.output_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        split_layout.addWidget(self.output_label)

        split_layout.addWidget(self.label("Playback: tick tracks to play together", "hint"))
        columns = QHBoxLayout()
        self.play_checks: dict[str, QCheckBox] = {}
        self.stem_plots: dict[str, pg.PlotWidget] = {}
        self.stem_curves: dict[str, pg.PlotDataItem] = {}
        for stem in STEMS:
            column = QVBoxLayout()
            check = QCheckBox(self.stem_name(stem))
            check.setChecked(True)
            check.setEnabled(False)
            check.stateChanged.connect(self.playback_selection_changed)
            self.play_checks[stem] = check
            plot = pg.PlotWidget(background="#ffffff")
            plot.setMinimumHeight(40)
            style_plot(plot, MINI_TICKS)
            for axis_name in ("bottom", "left"):
                axis = plot.getAxis(axis_name)
                font = QFont("Segoe UI")
                font.setPixelSize(9)
                axis.setTickFont(font)
            plot.getAxis("left").setWidth(28)
            self.stem_plots[stem] = plot
            self.stem_curves[stem] = plot.plot(pen=pg.mkPen("#8774b9", width=1.5))
            self.stem_curves[stem].setClipToView(True)
            column.addWidget(check)
            column.addWidget(plot, 1)
            columns.addLayout(column, 1)
        split_layout.addLayout(columns)

        split_layout.addLayout(self.transport_row(self.player, False))
        root.addWidget(split_card, 3)
        self.status = self.label("Ready", "hint")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.status)

    def refresh_devices(self) -> None:
        self.devices.clear()
        try:
            speakers = sc.all_speakers()
            default = sc.default_speaker()
            for speaker in speakers:
                self.devices.addItem(speaker.name, speaker.id)
                if default is not None and speaker.id == default.id:
                    self.devices.setCurrentIndex(self.devices.count() - 1)
            if not speakers:
                self.status.setText("No output devices found. You can still open an audio file.")
        except Exception as exc:
            self.status.setText(f"Could not list audio devices: {exc}")
        self.update_controls()

    def update_controls(self, *_args: object) -> None:
        busy = self.worker is not None
        recording = isinstance(self.worker, CaptureWorker)
        self.devices.setEnabled(not busy)
        self.refresh_button.setEnabled(not busy)
        self.record_button.setEnabled(not busy and self.devices.count() > 0)
        self.stop_button.setEnabled(recording and not self.worker.stop_requested.is_set())
        self.open_button.setEnabled(not busy)
        self.graph_source.setEnabled(not busy)
        for checkbox in self.checkboxes.values():
            checkbox.setEnabled(not busy)
        self.split_button.setEnabled(
            not busy and self.source is not None
            and any(box.isChecked() for box in self.checkboxes.values())
        )

    @staticmethod
    def stem_name(stem: str) -> str:
        return "Other" if stem == "residual" else FAMILY_LABELS[stem].split(" (")[0]

    def update_playback_controls(self, *_args: object) -> None:
        for player, source_row, rewind, play, pause, time_label in self.transports:
            ready = self.source is not None and not isinstance(self.worker, CaptureWorker) if source_row else player.loaded
            playing = player.playing
            for button, enabled in ((play, ready and not playing), (pause, ready and playing), (rewind, ready)):
                if button.isEnabled() != enabled:
                    button.setEnabled(enabled)
            total = self.source_duration if source_row else player.duration()
            text = format_elapsed(min(player.position(), total) if total else 0.0, total)
            if time_label.text() != text:
                time_label.setText(text)

    def playback_selection_changed(self, *_args: object) -> None:
        self.player.set_active({s for s, c in self.play_checks.items() if c.isChecked() and c.isEnabled()})

    def clear_stems(self) -> None:
        self.player.unload()
        for stem in STEMS:
            self.stem_curves[stem].clear()
            self.reset_range(self.stem_plots[stem])
            self.play_checks[stem].setEnabled(False)

    def show_stems(self, spectra: dict, audio: dict, rate: int) -> None:
        for stem, (frequencies, levels) in spectra.items():
            self.draw(self.stem_plots[stem], self.stem_curves[stem], frequencies, levels)
            self.play_checks[stem].setEnabled(True)
        self.player.load(audio, rate)
        self.playback_selection_changed()
        self.update_playback_controls()

    def draw(self, plot: pg.PlotWidget, curve: pg.PlotDataItem, frequencies: np.ndarray, levels: np.ndarray,
             expand_only: bool = False) -> None:
        """Plot a smoothed spectrum, fitting the dB range to it (growing only, for live data)."""
        x, y = smooth_spectrum(frequencies, levels)
        bottom, top = level_range(y)
        if expand_only:
            old_bottom, old_top = self.db_ranges.get(plot, (bottom, top))
            bottom, top = min(bottom, old_bottom), max(top, old_top)
        if self.db_ranges.get(plot) != (bottom, top):
            self.db_ranges[plot] = (bottom, top)
            set_db_range(plot, bottom, top)
        curve.setData(x, np.clip(y, bottom, top))

    def reset_range(self, plot: pg.PlotWidget) -> None:
        self.db_ranges.pop(plot, None)
        set_db_range(plot, DB_FLOOR - 5, DB_CEIL + 5)

    def set_source(self, path: Path) -> None:
        self.source_player.unload()
        self.clear_stems()
        self.source = path
        try:
            info = sf.info(str(path))
            self.source_duration = info.frames / info.samplerate
        except Exception:
            self.source_duration = 0.0
        self.output_label.setText("No stems exported yet.")
        self.source_label.setText(f"Source: {path}")
        self.graph_source.blockSignals(True)
        self.graph_source.clear()
        self.graph_source.addItem("Mix", "mix")
        self.graph_source.blockSignals(False)
        self.analyze(path)

    def open_audio(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open audio", "", "Audio files (*.wav *.flac *.ogg *.aif *.aiff *.mp3);;All files (*)",
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if filename:
            self.set_source(Path(filename))

    def start_recording(self) -> None:
        dialog = QFileDialog(self, "Save recording")
        # soundcard initialises COM as multithreaded on the GUI thread, which makes native dialogs hang.
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter("WAV audio (*.wav)")
        dialog.setDefaultSuffix("wav")
        dialog.selectFile("recording.wav")
        if not dialog.exec():
            return
        path = Path(dialog.selectedFiles()[0])
        if path.suffix.lower() != ".wav":
            QMessageBox.warning(self, "Invalid file name", "Choose a file name ending in .wav.")
            return
        self.reset_range(self.plot)
        self.worker = CaptureWorker(self.devices.currentData(), path)
        self.worker.spectrum_ready.connect(self.show_spectrum)
        self.worker.saved.connect(self.recording_saved)
        self.start_worker("Recording system output…")

    def stop_recording(self) -> None:
        if isinstance(self.worker, CaptureWorker):
            self.worker.stop()
            self.status.setText("Finishing recording…")
            self.update_controls()

    def recording_saved(self, filename: str) -> None:
        # Analysis is started when the recording thread has finished.
        self.pending_recording = Path(filename)

    def analyze(self, path: Path) -> None:
        self.curve.clear()
        self.worker = AnalysisWorker(path)
        self.worker.result.connect(self.show_spectrum)
        self.start_worker(f"Analyzing {path.name}…")

    def graph_selection_changed(self) -> None:
        key = self.graph_source.currentData()
        path = self.source if key == "mix" else self.stem_paths.get(key)
        if path is not None and self.worker is None:
            self.analyze(path)

    def show_spectrum(self, frequencies: np.ndarray, levels: np.ndarray) -> None:
        self.last_spectrum = (frequencies, levels)
        if not self.live_shown:
            self.draw(self.plot, self.curve, frequencies, levels, expand_only=isinstance(self.worker, CaptureWorker))

    def update_live_spectrum(self) -> None:
        player = self.source_player
        if player.playing and player.loaded and not isinstance(self.worker, CaptureWorker):
            end = player.frame
            samples = player.tracks["source"][max(0, end - FFT_SIZE):end]
            if len(samples):
                self.live_shown = True
                frequencies, levels = spectrum(samples, player.rate)
                if self.live_levels is not None:
                    levels = 0.5 * levels + 0.5 * self.live_levels
                self.live_levels = levels
                self.draw(self.plot, self.curve, frequencies, levels, expand_only=True)
        elif self.live_shown:
            self.live_shown = False
            self.live_levels = None
            if self.last_spectrum is not None:
                self.draw(self.plot, self.curve, *self.last_spectrum)

    def start_separation(self) -> None:
        if self.source is None:
            return
        dialog = QFileDialog(self, "Choose a folder for exported stems", str(self.source.parent))
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setLabelText(QFileDialog.DialogLabel.FileName, "Output folder:")
        dialog.selectFile(str(self.source.parent))
        if not dialog.exec():
            return
        output = dialog.selectedFiles()[0]
        selected = tuple(stem for stem, box in self.checkboxes.items() if box.isChecked())
        self.worker = SeparationWorker(self.source, Path(output), selected)
        self.worker.result.connect(self.separation_finished)
        self.start_worker("Separating locally… The first run downloads the model; this may take a while.")

    def separation_finished(self, paths: dict[str, Path], report: str) -> None:
        self.stem_paths = paths
        self.graph_source.blockSignals(True)
        self.graph_source.clear()
        self.graph_source.addItem("Mix", "mix")
        for stem in paths:
            self.graph_source.addItem(FAMILY_LABELS[stem].split(" (")[0], stem)
        self.graph_source.blockSignals(False)
        text = f"Stems saved in: {next(iter(paths.values())).parent}"
        self.output_label.setText(f"{text}\n{report}" if report else text)
        self.pending_stems = True

    def start_worker(self, message: str) -> None:
        assert self.worker is not None
        self.pending_recording: Path | None = None
        self.pending_analysis: Path | None = None
        self.worker.error.connect(self.show_error)
        self.worker.finished.connect(self.worker_finished)
        self.status.setText(message)
        self.update_controls()
        self.worker.start()

    def worker_finished(self) -> None:
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        if self.pending_stems:
            self.pending_stems = False
            self.worker = StemLoadWorker(self.stem_paths)
            self.worker.result.connect(self.show_stems)
            self.start_worker("Loading stems for playback…")
            self.pending_analysis = self.source
            return
        if self.pending_recording is not None:
            path = self.pending_recording
            self.pending_recording = None
            self.set_source(path)
            return
        if self.pending_analysis is not None:
            path = self.pending_analysis
            self.pending_analysis = None
            self.analyze(path)
            return
        if isinstance(worker, AnalysisWorker) and self.status.text().startswith("Analyzing"):
            self.status.setText("Spectrum ready.")
        self.update_controls()

    def show_error(self, message: str) -> None:
        if isinstance(self.worker, CaptureWorker):
            self.curve.clear()
        self.status.setText(message.splitlines()[0])
        QMessageBox.critical(self, "StemSplit", message)

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            QMessageBox.information(self, "Please wait", "Finish the current operation before closing StemSplit.")
            event.ignore()
        else:
            self.player.unload()
            self.source_player.unload()
            event.accept()
