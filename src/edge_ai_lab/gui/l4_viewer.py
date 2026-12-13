"""L4 viewer: demo data, preprocessing parameters and their effect.

Two tools share one toolbar: *Signals* (raw and preprocessed signal, spectra,
features of the windows; or, in live mode, the file replayed as an endless
data stream and processed online) and *Images* (original and preprocessed image with
its annotations, augmentation preview, YOLO export). The configuration is
saved in the JSON format used by the L4 guide's scripts.
"""

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from matplotlib.axes import Axes
from PyQt6.QtCore import QElapsedTimer, Qt, QTimer
from PyQt6.QtGui import QHideEvent, QImage, QPixmap, QResizeEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from scipy import signal as scipy_signal

from edge_ai_lab import datasets
from edge_ai_lab.gui.background import Progress, Task
from edge_ai_lab.gui.lab_tools import default_workspace, l4_data_dir
from edge_ai_lab.gui.plot_canvas import PlotCanvas
from edge_ai_lab.gui.theme import ThemeManager
from edge_ai_lab.i18n import Translator
from edge_ai_lab.preprocessing import demo_data, images, signals, stream

PANEL_WIDTH = 300
L5_DATASET_NAME = "demo_l4"
RECOMPUTE_DELAY_MS = 300
LIVE_TICK_MS = 100  # how often the stream is read and the plots updated
LIVE_SPEEDS = (0.5, 1.0, 2.0, 5.0, 10.0)
FEATURE_REDRAW_S = 0.5  # the feature plots are redrawn at most this often
TREND_S = 60.0  # feature-over-time plot: the last minute of stream
LABEL_COLORS = ("tab:green", "tab:orange", "tab:red", "tab:purple", "tab:brown")
BOX_COLORS = ((0, 0, 255), (255, 0, 0), (0, 160, 0), (0, 200, 255))
NORMALIZATION_KEYS = {
    "zscore": "l4.norm.zscore",
    "minmax": "l4.norm.minmax",
    "niciuna": "l4.norm.none",
}
FILTER_KEYS = {
    "niciunul": "l4.filter.none",
    "gaussian": "l4.filter.gaussian",
    "median": "l4.filter.median",
}


def default_data_dir() -> Path:
    """Return the folder where demo data is generated (nobody signed in)."""
    return l4_data_dir(None)


def double_spin(
    low: float, high: float, value: float, step: float = 1.0, decimals: int = 1
) -> QDoubleSpinBox:
    """Return a configured floating-point spin box."""
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    box.setValue(value)
    return box


def int_spin(low: int, high: int, value: int, step: int = 1) -> QSpinBox:
    """Return a configured integer spin box."""
    box = QSpinBox()
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setValue(value)
    return box


def side_panel(form: QFormLayout) -> QWidget:
    """Wrap a form in a fixed-width panel that scrolls on short windows."""
    panel = QWidget()
    panel.setLayout(form)
    panel.setFixedWidth(PANEL_WIDTH)
    scroll = QScrollArea()
    scroll.setWidget(panel)
    scroll.setWidgetResizable(True)  # follows the height
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    bar = scroll.verticalScrollBar()
    scroll.setFixedWidth(PANEL_WIDTH + (bar.sizeHint().width() if bar else 0))
    return scroll


class SignalTool(QWidget):
    """Raw and preprocessed signal, spectra and window features."""

    def __init__(self, translator: Translator, parent: QWidget | None = None):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self.recording: signals.Recording | None = None
        self.intervals: list[signals.Interval] | None = None
        self.result: signals.SignalResult | None = None
        self.error: str | None = None
        self._channels: list[tuple[int, int, str]] = []
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(RECOMPUTE_DELAY_MS)
        self._timer.timeout.connect(self.update_view)
        self.stream: stream.LoopingStream | None = None
        self.processor: stream.OnlineProcessor | None = None
        self.clock = 0.0  # stream time [s]
        self._cost_ms = 0.0
        self._features_drawn = 0.0
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(LIVE_TICK_MS)
        self._live_timer.timeout.connect(self._live_tick)
        self._elapsed = QElapsedTimer()

        self.open_button = QPushButton()
        self.open_button.clicked.connect(self._choose_file)
        self.csv_rate = double_spin(0.1, 100_000, 100, 10, 1)
        self.live_box = QGroupBox()
        self.live_button = QPushButton()
        self.live_button.setCheckable(True)
        self.live_button.toggled.connect(self.set_live)
        self.speed = QComboBox()
        for speed in LIVE_SPEEDS:
            self.speed.addItem(f"{speed:g}\N{MULTIPLICATION SIGN}", speed)
        self.speed.setCurrentIndex(LIVE_SPEEDS.index(1.0))
        self.speed_label = QLabel()
        self.live_hint = QLabel()
        self.live_hint.setWordWrap(True)
        live_form = QFormLayout(self.live_box)
        live_form.addRow(self.live_button)
        live_form.addRow(self.speed_label, self.speed)
        live_form.addRow(self.live_hint)
        self.channel = QComboBox()
        self.notch = QCheckBox()
        self.notch.setChecked(True)
        self.highpass = double_spin(0, 100, 0, 0.1)
        self.lowpass = double_spin(0, 500, 15)
        self.median = int_spin(0, 51, 0)
        self.normalization = QComboBox()
        for method in signals.NORMALIZATIONS:
            self.normalization.addItem("", method)
        self.window_length = double_spin(0.1, 30, 2.0, 0.5)
        self.overlap = double_spin(0, 0.9, 0.5, 0.1)
        self.feature_x = QComboBox()
        self.feature_y = QComboBox()
        for combo, default in (
            (self.feature_x, "rms"),
            (self.feature_y, "frecv_dominanta_hz"),
        ):
            combo.addItems(signals.FEATURE_NAMES)
            combo.setCurrentText(default)
        self.export_button = QPushButton()
        self.export_button.clicked.connect(self._export)
        self.report = QLabel()
        self.report.setWordWrap(True)

        self.form = QFormLayout()
        self.form.addRow(self.open_button)
        self.form.addRow(QLabel(), self.csv_rate)
        self.form.addRow(self.live_box)
        self._labels: dict[str, QWidget] = {
            "l4.signals.csv_rate": self.csv_rate,
            "l4.signals.channel": self.channel,
            "l4.signals.highpass": self.highpass,
            "l4.signals.lowpass": self.lowpass,
            "l4.signals.median": self.median,
            "l4.signals.normalization": self.normalization,
            "l4.signals.window": self.window_length,
            "l4.signals.overlap": self.overlap,
            "l4.signals.feature_x": self.feature_x,
            "l4.signals.feature_y": self.feature_y,
        }
        self.form.addRow(self.notch)
        for widget in self._labels.values():
            if widget is not self.csv_rate:  # already placed under "Open"
                self.form.addRow(QLabel(), widget)
        self.form.addRow(self.export_button)
        self.form.addRow(self.report)

        self.plot = PlotCanvas()
        self.figure = self.plot.figure
        layout = QHBoxLayout(self)
        layout.addWidget(side_panel(self.form))
        layout.addWidget(self.plot, stretch=1)

        for spin in (self.highpass, self.lowpass, self.window_length, self.overlap):
            spin.valueChanged.connect(self.schedule)
        self.median.valueChanged.connect(self.schedule)
        for combo in (self.channel, self.normalization, self.feature_x, self.feature_y):
            combo.currentIndexChanged.connect(self.schedule)
        self.notch.toggled.connect(self.schedule)
        self.retranslate()

    def hideEvent(self, event: QHideEvent | None) -> None:
        """Stop the stream when the tab is left."""
        self.set_live(False)
        super().hideEvent(event)

    @property
    def live(self) -> bool:
        """Tell whether the live stream is running."""
        return self.stream is not None

    def set_live(self, on: bool) -> None:
        """Start or stop the live data stream."""
        if on == self.live:
            self._update_live_button()
            return
        if on:
            self._start_stream()
        else:
            self._live_timer.stop()
            self.stream = self.processor = None
            self.update_view()
        self._update_live_button()

    def _update_live_button(self) -> None:
        tr = self._translator.translate
        self.live_button.blockSignals(True)
        self.live_button.setChecked(self.live)
        self.live_button.blockSignals(False)
        self.live_button.setText(tr("l4.live.stop" if self.live else "l4.live.start"))
        self.live_button.setEnabled(self.live or bool(self._channels))
        self.open_button.setEnabled(not self.live)
        self.export_button.setVisible(not self.live)

    def _start_stream(self) -> None:
        if self.recording is None or not self._channels:
            return
        config = self.config()
        try:
            self.stream = stream.LoopingStream(
                self.recording, config["sursa"], config["canal"], self.intervals
            )
        except ValueError as error:
            self.stream, self.error = None, str(error)
            self.update_view()
            return
        self.clock = 0.0
        self._new_processor()
        self._elapsed.start()
        self._live_timer.start()

    def _new_processor(self) -> None:
        """Process the stream with the panel's parameters, from now on."""
        assert self.stream is not None
        self.processor = stream.OnlineProcessor(
            self.stream.rate, self.config(), self.stream.label
        )
        self._build_live_axes()

    def advance(self, seconds: float) -> list[stream.Window]:
        """Let ``seconds`` of stream arrive and process them."""
        if self.stream is None or self.processor is None:
            return []
        self.clock += seconds
        t, x = self.stream.read(self.clock)
        started = time.perf_counter()
        done = self.processor.push(t, x)
        self._cost_ms = (time.perf_counter() - started) * 1000
        self._draw_live()
        return done

    def _live_tick(self) -> None:
        elapsed = min(self._elapsed.restart() / 1000, 0.5)  # no jump after a stall
        self.advance(elapsed * float(self.speed.currentData()))

    def schedule(self) -> None:
        """Recompute shortly after the last parameter change."""
        self._timer.start()

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        tr = self._translator.translate
        self.open_button.setText(tr("l4.signals.open"))
        self.open_button.setToolTip(tr("l4.signals.open.tip"))
        self.csv_rate.setToolTip(tr("l4.signals.csv_rate.tip"))
        self.live_box.setTitle(tr("l4.live.title"))
        self.speed_label.setText(tr("l4.live.speed"))
        self.live_hint.setText(tr("l4.live.hint"))
        self._update_live_button()
        self.notch.setText(tr("l4.signals.notch"))
        self.export_button.setText(tr("l4.signals.export"))
        for key, widget in self._labels.items():
            label = self.form.labelForField(widget)
            if isinstance(label, QLabel):
                label.setText(tr(key))
        for index, method in enumerate(signals.NORMALIZATIONS):
            self.normalization.setItemText(index, tr(NORMALIZATION_KEYS[method]))
        self.update_view()

    def load(self, path: Path) -> None:
        """Load a signal file and, if present, ``sesiuni.csv`` next to it.

        Besides the L2 format, any CSV with numeric columns is accepted
        (see :func:`signals.load_csv`).
        """
        self.set_live(False)
        try:
            self.recording = signals.load_csv(path, self.csv_rate.value())
            labels = path.with_name(demo_data.LABELS_FILE)
            self.intervals = signals.load_intervals(labels) if labels.exists() else None
            self.error = None
        except (OSError, KeyError, ValueError, UnicodeDecodeError) as error:
            self.recording, self.error = None, str(error)
        self._channels = self.recording.channels() if self.recording else []
        self.channel.blockSignals(True)
        self.channel.clear()
        for source, channel, unit in self._channels:
            self.channel.addItem(f"{source} / {channel} ({unit})")
        self.channel.blockSignals(False)
        self._update_live_button()
        self.update_view()

    def _choose_file(self) -> None:
        tr = self._translator.translate
        path, _ = QFileDialog.getOpenFileName(
            self, tr("l4.signals.open"), "", "CSV (*.csv)"
        )
        if path:
            self.load(Path(path))

    def config(self) -> signals.Config:
        """Return the configuration chosen in the panel."""
        index = self.channel.currentIndex()
        source, channel = self._channels[index][:2] if index >= 0 else (1, 0)
        filters: list[dict[str, Any]] = []
        if self.notch.isChecked():
            filters.append({"tip": "opreste_banda", "frecventa": 50, "q": 30})
        if self.highpass.value() > 0:
            filters.append({"tip": "trece_sus", "frecventa": self.highpass.value()})
        if self.lowpass.value() > 0:
            filters.append({"tip": "trece_jos", "frecventa": self.lowpass.value()})
        if self.median.value() > 0:
            filters.append({"tip": "median", "lungime": self.median.value()})
        return {
            **signals.DEFAULT_CONFIG,
            "sursa": source,
            "canal": channel,
            "filtre": filters,
            "normalizare": self.normalization.currentData(),
            "fereastra_s": self.window_length.value(),
            "suprapunere": self.overlap.value(),
        }

    def set_config(self, config: signals.Config) -> None:
        """Show ``config`` in the panel (missing keys keep their value)."""
        kinds = {spec["tip"]: spec for spec in config.get("filtre", [])}
        self.notch.setChecked("opreste_banda" in kinds)
        self.highpass.setValue(kinds.get("trece_sus", {}).get("frecventa", 0))
        self.lowpass.setValue(kinds.get("trece_jos", {}).get("frecventa", 0))
        self.median.setValue(kinds.get("median", {}).get("lungime", 0))
        method = config.get("normalizare", "zscore")
        if method in signals.NORMALIZATIONS:
            self.normalization.setCurrentIndex(signals.NORMALIZATIONS.index(method))
        self.window_length.setValue(
            config.get("fereastra_s", self.window_length.value())
        )
        self.overlap.setValue(config.get("suprapunere", self.overlap.value()))
        wanted = (config.get("sursa"), config.get("canal"))
        for index, (source, channel, _) in enumerate(self._channels):
            if (source, channel) == wanted:
                self.channel.setCurrentIndex(index)
        self.update_view()

    def update_view(self) -> None:
        """Run the pipeline with the current parameters and redraw."""
        self._timer.stop()
        if self.live:
            self._apply_live_parameters()
            return
        tr = self._translator.translate
        self.figure.clear()
        if self.recording is None or not self._channels:
            self.result = None
            self.report.setText(
                tr("l4.error", message=self.error) if self.error else ""
            )
            self.export_button.setEnabled(False)
            self.plot.redraw()
            return
        config = self.config()
        self.result = signals.run(self.recording, config, self.intervals)
        self.export_button.setEnabled(len(self.result.table) > 0)
        self.report.setText(self._report_text(self.result.report))

        grid = self.figure.add_gridspec(3, 2)
        ax_raw = self.figure.add_subplot(grid[0, :])
        ax_new = self.figure.add_subplot(grid[1, :], sharex=ax_raw)
        ax_psd = self.figure.add_subplot(grid[2, 0])
        ax_feat = self.figure.add_subplot(grid[2, 1])
        time, raw = self.recording.select(config["sursa"], config["canal"])
        ax_raw.plot(time, raw, linewidth=0.5, color="tab:gray")
        ax_raw.set_title(tr("l4.plot.raw"))
        ax_new.plot(self.result.time, self.result.processed, linewidth=0.5)
        ax_new.set_title(tr("l4.plot.processed"))
        ax_new.set_xlabel(tr("l4.plot.time"))
        self._shade_intervals(ax_raw)
        self._shade_intervals(ax_new)
        self._plot_spectra(ax_psd)
        self._plot_features(ax_feat)
        self.plot.redraw()

    def _apply_live_parameters(self) -> None:
        """Use changed parameters at once; another channel restarts the stream."""
        assert self.stream is not None and self.processor is not None
        config = self.config()
        old = self.processor.config
        if (config["sursa"], config["canal"]) != (old["sursa"], old["canal"]):
            self._start_stream()
        elif config != old:
            self._new_processor()
        else:  # same parameters (language or theme changed): keep the history
            self._set_live_titles()
            self._features_drawn = 0.0
        self._draw_live()

    def _build_live_axes(self) -> None:
        self.figure.clear()
        grid = self.figure.add_gridspec(3, 2)
        self.ax_stream = self.figure.add_subplot(grid[0, :])
        self.ax_online = self.figure.add_subplot(grid[1, :], sharex=self.ax_stream)
        self.ax_scatter = self.figure.add_subplot(grid[2, 0])
        self.ax_trend = self.figure.add_subplot(grid[2, 1])
        (self.raw_line,) = self.ax_stream.plot([], [], lw=0.5, color="tab:gray")
        (self.online_line,) = self.ax_online.plot([], [], lw=0.6)
        self._set_live_titles()
        self._features_drawn = 0.0

    def _set_live_titles(self) -> None:
        tr = self._translator.translate
        seconds = f"{stream.DISPLAY_S:g}"
        self.ax_stream.set_title(tr("l4.plot.stream_raw", seconds=seconds))
        self.ax_online.set_title(tr("l4.plot.stream_processed"))
        self.ax_online.set_xlabel(tr("l4.plot.time"))

    def _draw_live(self) -> None:
        assert self.stream is not None and self.processor is not None
        processor = self.processor
        self.raw_line.set_data(processor.raw_t, processor.raw_x)
        self.online_line.set_data(processor.out_t, processor.out_x)
        if len(processor.raw_t):
            end = float(processor.raw_t[-1])
            self.ax_stream.set_xlim(end - stream.DISPLAY_S, end)
        for axis in (self.ax_stream, self.ax_online):
            axis.relim()
            axis.autoscale_view(scalex=False)
        now = time.monotonic()
        if now - self._features_drawn >= FEATURE_REDRAW_S:
            self._features_drawn = now
            self._draw_live_features()
        self.report.setText(self._live_text())
        self.plot.redraw()

    def _draw_live_features(self) -> None:
        assert self.processor is not None
        tr = self._translator.translate
        windows = self.processor.windows
        fx, fy = self.feature_x.currentText(), self.feature_y.currentText()
        ix, iy = signals.FEATURE_NAMES.index(fx), signals.FEATURE_NAMES.index(fy)
        self.ax_scatter.clear()
        self.ax_trend.clear()
        self.ax_scatter.set_title(tr("l4.plot.features", count=len(windows)))
        self.ax_trend.set_title(tr("l4.plot.feature_trend", feature=fy))
        self.ax_scatter.set_xlabel(fx)
        self.ax_scatter.set_ylabel(fy)
        self.ax_trend.set_xlabel(tr("l4.plot.time"))
        if not windows:
            return
        names = sorted({w.label for w in windows})
        recent = windows[-1].start - TREND_S
        for i, name in enumerate(names):
            color = LABEL_COLORS[i % len(LABEL_COLORS)]
            group = [w for w in windows if w.label == name]
            self.ax_scatter.scatter(
                [w.values[ix] for w in group],
                [w.values[iy] for w in group],
                s=12,
                color=color,
                label=name or "-",
            )
            late = [w for w in group if w.start >= recent]
            self.ax_trend.scatter(
                [w.start for w in late], [w.values[iy] for w in late], s=10, color=color
            )
        self.ax_scatter.legend()

    def _live_text(self) -> str:
        assert self.stream is not None and self.processor is not None
        tr = self._translator.translate
        stats = self.processor.stats
        text = tr(
            "l4.live.info",
            rate=f"{self.stream.rate:g}",
            loop=self.stream.loops + 1,
            time=f"{self.clock:.1f}",
            received=stats.received,
            duplicates=stats.duplicates,
            missing=stats.missing_values,
            gaps=stats.gaps,
            spikes=stats.spikes,
            windows=stats.windows,
            cost=f"{self._cost_ms:.1f}",
            tick=LIVE_TICK_MS,
        )
        if stats.skipped_filters:
            skipped = ", ".join(stats.skipped_filters)
            text += "\n" + tr("l4.report.skipped", filters=skipped)
        return text

    def _report_text(self, report: signals.ValidationReport) -> str:
        tr = self._translator.translate
        gaps = ", ".join(f"{a:.2f}–{b:.2f} s" for a, b in report.gaps)
        text = tr(
            "l4.report",
            rate=f"{report.rate_hz:g}",
            duplicates=report.duplicates,
            missing=report.missing_values,
            spikes=report.spikes,
            gaps=gaps or tr("l4.report.no_gaps"),
        )
        if report.skipped_filters:
            skipped = ", ".join(report.skipped_filters)
            text += "\n" + tr("l4.report.skipped", filters=skipped)
        return text

    def _shade_intervals(self, axis: Axes) -> None:
        if not self.intervals:
            return
        names = sorted({interval.label for interval in self.intervals})
        for interval in self.intervals:
            color = LABEL_COLORS[names.index(interval.label) % len(LABEL_COLORS)]
            axis.axvspan(interval.start, interval.stop, color=color, alpha=0.12, lw=0)

    def _plot_spectra(self, axis: Axes) -> None:
        assert self.result is not None
        tr = self._translator.translate
        rate = self.result.report.rate_hz
        for values, key in (
            (self.result.validated, "l4.plot.before"),
            (self.result.processed, "l4.plot.after"),
        ):
            values = values[~np.isnan(values)]
            freqs, power = scipy_signal.welch(
                values, rate, nperseg=min(1024, len(values))
            )
            axis.semilogy(freqs, power / power.max(), label=tr(key), linewidth=1)
        axis.set_title(tr("l4.plot.spectrum"))
        axis.set_xlabel(tr("l4.plot.frequency"))
        axis.legend()

    def _plot_features(self, axis: Axes) -> None:
        assert self.result is not None
        table = self.result.table
        fx, fy = self.feature_x.currentText(), self.feature_y.currentText()
        axis.set_title(self._translator.translate("l4.plot.features", count=len(table)))
        if not len(table):
            return
        x, y = table.column(fx), table.column(fy)
        labels = np.array(table.labels)
        for i, label in enumerate(sorted(set(table.labels))):
            mask = labels == label
            color = LABEL_COLORS[i % len(LABEL_COLORS)]
            axis.scatter(x[mask], y[mask], s=12, color=color, label=label or "-")
        axis.set_xlabel(fx)
        axis.set_ylabel(fy)
        axis.legend()

    def _export(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            self._translator.translate("l4.signals.export"),
            "caracteristici.csv",
            "CSV (*.csv)",
        )
        if path:
            self.result.table.save_csv(Path(path))


def to_pixmap(image: images.Image, width: int, height: int) -> QPixmap:
    """Convert a BGR image to a pixmap fitting ``width`` x ``height``."""
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    qimage = QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage).scaled(
        max(width, 1),
        max(height, 1),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def draw_boxes(item: images.Annotated, names: list[str]) -> images.Image:
    """Return a copy of the image with its boxes and class names drawn."""
    image = item.image.copy()
    for cls, (x1, y1, x2, y2) in zip(
        item.classes, item.corners.astype(int), strict=True
    ):
        color = BOX_COLORS[int(cls) % len(BOX_COLORS)]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        name = names[cls] if cls < len(names) else str(cls)
        position = (int(x1), max(15, int(y1) - 5))
        cv2.putText(image, name, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image


class ImageTool(QWidget):
    """Original and preprocessed (optionally augmented) annotated image."""

    def __init__(self, translator: Translator, parent: QWidget | None = None):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self.folder: Path | None = None
        self.paths: list[Path] = []
        self.names: list[str] = []
        self.seed = 0
        self.task: Task | None = None
        self.processed: images.Annotated | None = None

        self.open_button = QPushButton()
        self.open_button.clicked.connect(self._choose_folder)
        self.files = QListWidget()
        self.image_size = int_spin(160, 1280, 640, 32)
        self.clahe = QCheckBox()
        self.clahe.setChecked(True)
        self.filter = QComboBox()
        for name in images.FILTERS:
            self.filter.addItem("", name)
        self.kernel = int_spin(1, 15, 3, 2)
        self.gray = QCheckBox()
        self.augment = QCheckBox()
        self.rotation = double_spin(0, 45, 10, 1, 0)
        self.scale = double_spin(0, 0.5, 0.2, 0.05, 2)
        self.brightness = double_spin(0, 0.9, 0.3, 0.05, 2)
        self.variant_button = QPushButton()
        self.variant_button.clicked.connect(self.next_variant)
        self.export_button = QPushButton()
        self.export_button.clicked.connect(self._choose_export_folder)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.before = QLabel()
        self.after = QLabel()
        for label in (self.before, self.after):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(200, 150)
        self.before_title = QLabel()
        self.after_title = QLabel()

        self.form = QFormLayout()
        self.form.addRow(self.open_button)
        self.form.addRow(self.files)
        self._labels: dict[str, QWidget] = {
            "l4.images.size": self.image_size,
            "l4.images.filter": self.filter,
            "l4.images.kernel": self.kernel,
            "l4.images.rotation": self.rotation,
            "l4.images.scale": self.scale,
            "l4.images.brightness": self.brightness,
        }
        self.form.addRow(QLabel(), self.image_size)
        self.form.addRow(self.clahe)
        self.form.addRow(QLabel(), self.filter)
        self.form.addRow(QLabel(), self.kernel)
        self.form.addRow(self.gray)
        self.form.addRow(self.augment)
        self.form.addRow(QLabel(), self.rotation)
        self.form.addRow(QLabel(), self.scale)
        self.form.addRow(QLabel(), self.brightness)
        self.form.addRow(self.variant_button)
        self.form.addRow(self.export_button)
        self.form.addRow(self.info)

        columns = QHBoxLayout()
        for title, label in (
            (self.before_title, self.before),
            (self.after_title, self.after),
        ):
            column = QVBoxLayout()
            column.addWidget(title)
            column.addWidget(label, stretch=1)
            columns.addLayout(column, stretch=1)
        layout = QHBoxLayout(self)
        layout.addWidget(side_panel(self.form))
        layout.addLayout(columns, stretch=1)

        self.files.currentRowChanged.connect(self.update_view)
        for int_box in (self.image_size, self.kernel):
            int_box.valueChanged.connect(self.update_view)
        for float_box in (self.rotation, self.scale, self.brightness):
            float_box.valueChanged.connect(self.update_view)
        for check in (self.clahe, self.gray, self.augment):
            check.toggled.connect(self.update_view)
        self.filter.currentIndexChanged.connect(self.update_view)
        self.retranslate()

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        tr = self._translator.translate
        self.open_button.setText(tr("l4.images.open"))
        self.clahe.setText(tr("l4.images.clahe"))
        self.gray.setText(tr("l4.images.gray"))
        self.augment.setText(tr("l4.images.augment"))
        self.variant_button.setText(tr("l4.images.variant"))
        self.export_button.setText(tr("l4.images.export"))
        self.before_title.setText(f"<b>{tr('l4.images.original')}</b>")
        self.after_title.setText(f"<b>{tr('l4.images.processed')}</b>")
        for key, widget in self._labels.items():
            label = self.form.labelForField(widget)
            if isinstance(label, QLabel):
                label.setText(tr(key))
        for index, name in enumerate(images.FILTERS):
            self.filter.setItemText(index, tr(FILTER_KEYS[name]))
        self.update_view()

    def load(self, folder: Path) -> None:
        """List the images of ``folder`` and show the first one."""
        self.folder = folder
        self.names = images.class_names(folder)
        self.paths = images.list_images(folder) if folder.is_dir() else []
        self.files.blockSignals(True)
        self.files.clear()
        self.files.addItems([path.name for path in self.paths])
        self.files.blockSignals(False)
        self.files.setCurrentRow(0 if self.paths else -1)
        self.export_button.setEnabled(bool(self.paths))
        self.update_view()

    def _choose_folder(self) -> None:
        tr = self._translator.translate
        folder = QFileDialog.getExistingDirectory(self, tr("l4.images.open"))
        if folder:
            self.load(Path(folder))

    def config(self) -> images.Config:
        """Return the configuration chosen in the panel."""
        return {
            **images.DEFAULT_CONFIG,
            "dimensiune": self.image_size.value(),
            "contrast_clahe": self.clahe.isChecked(),
            "filtru": self.filter.currentData(),
            "nucleu": self.kernel.value(),
            "tonuri_gri": self.gray.isChecked(),
            "rotatie_grade": self.rotation.value(),
            "scalare": self.scale.value(),
            "luminozitate": self.brightness.value(),
        }

    def set_config(self, config: images.Config) -> None:
        """Show ``config`` in the panel (missing keys keep their value)."""
        self.image_size.setValue(config.get("dimensiune", self.image_size.value()))
        self.clahe.setChecked(config.get("contrast_clahe", self.clahe.isChecked()))
        name = config.get("filtru", "niciunul")
        if name in images.FILTERS:
            self.filter.setCurrentIndex(images.FILTERS.index(name))
        self.kernel.setValue(config.get("nucleu", self.kernel.value()))
        self.gray.setChecked(config.get("tonuri_gri", self.gray.isChecked()))
        self.rotation.setValue(config.get("rotatie_grade", self.rotation.value()))
        self.scale.setValue(config.get("scalare", self.scale.value()))
        self.brightness.setValue(config.get("luminozitate", self.brightness.value()))

    def next_variant(self) -> None:
        """Show another random augmentation of the current image."""
        self.seed += 1
        if self.augment.isChecked():
            self.update_view()
        else:
            self.augment.setChecked(True)

    def update_view(self) -> None:
        """Preprocess the selected image and show both versions."""
        row = self.files.currentRow()
        if row < 0 or row >= len(self.paths):
            self.before.clear()
            self.after.clear()
            self.processed = None
            return
        tr = self._translator.translate
        config = self.config()
        try:
            original = images.load(self.paths[row])
        except ValueError as error:
            self.info.setText(tr("l4.error", message=error))
            return
        processed = images.preprocess(original, config)
        if self.augment.isChecked():
            rng = np.random.default_rng(self.seed)
            processed = images.augment(processed, config, rng)
        self.processed = processed
        width, height = self.before.width(), self.before.height()
        self.before.setPixmap(
            to_pixmap(draw_boxes(original, self.names), width, height)
        )
        self.after.setPixmap(
            to_pixmap(draw_boxes(processed, self.names), width, height)
        )
        h, w = original.image.shape[:2]
        self.info.setText(
            tr(
                "l4.images.info",
                width=w,
                height=h,
                objects=len(original.classes),
                new_width=processed.image.shape[1],
                new_height=processed.image.shape[0],
                new_objects=len(processed.classes),
            )
        )

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """Rescale the images to the new size."""
        super().resizeEvent(event)
        self.update_view()

    def _choose_export_folder(self) -> None:
        tr = self._translator.translate
        folder = QFileDialog.getExistingDirectory(self, tr("l4.images.export"))
        if folder:
            self.export(Path(folder) / "set_yolo")

    def export(self, out: Path) -> Task | None:
        """Export the YOLO dataset to ``out`` in the background."""
        if self.folder is None or self.task is not None:
            return None
        source, config = self.folder, self.config()

        def work(progress: Progress) -> dict[str, int]:
            return images.export_yolo(source, out, config, progress=progress)

        self.task = Task(work, self)
        self.task.progress.connect(self._show_progress)
        self.task.succeeded.connect(lambda counts: self._exported(out, counts))
        self.task.failed.connect(self._failed)
        self.task.finished.connect(self._task_finished)
        self.export_button.setEnabled(False)
        self.task.start()
        return self.task

    def _show_progress(self, done: int, total: int) -> None:
        self.info.setText(
            self._translator.translate("l4.images.exporting", done=done, total=total)
        )

    def _exported(self, out: Path, counts: dict[str, int]) -> None:
        self.info.setText(
            self._translator.translate("l4.images.exported", path=out, **counts)
        )

    def _failed(self, message: str) -> None:
        self.info.setText(self._translator.translate("l4.error", message=message))

    def _task_finished(self) -> None:
        self.task = None
        self.export_button.setEnabled(bool(self.paths))


class PreprocessingViewer(QWidget):
    """The L4 tools: demo data and configuration toolbar, signals, images."""

    def __init__(
        self,
        translator: Translator,
        theme_manager: ThemeManager | None = None,
        data_dir: Path | None = None,
        datasets_root: Path | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self.data_dir = data_dir or default_data_dir()
        # where L5 keeps its datasets (L5/seturi of the same workspace)
        self.datasets_root = datasets_root or (
            default_workspace("L5") / datasets.DATASETS_DIR
        )
        self.task: Task | None = None

        self.folder_label = QLabel()
        self.folder_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        # a long path is cut, not the buttons next to it
        self.folder_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.generate_button = QPushButton()
        self.generate_button.clicked.connect(self.generate)
        self.load_button = QPushButton()
        self.load_button.clicked.connect(self._choose_config_to_load)
        self.save_button = QPushButton()
        self.save_button.clicked.connect(self._choose_config_to_save)
        self.to_l5_button = QPushButton()
        self.to_l5_button.clicked.connect(self._ask_l5_dataset)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.status = QLabel()
        self.status.setWordWrap(True)

        bar = QHBoxLayout()
        bar.addWidget(self.folder_label, stretch=1)
        bar.addWidget(self.progress)
        for button in (
            self.generate_button,
            self.to_l5_button,
            self.load_button,
            self.save_button,
        ):
            bar.addWidget(button)

        self.signal_tool = SignalTool(translator)
        self.image_tool = ImageTool(translator)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.signal_tool, "")
        self.tabs.addTab(self.image_tool, "")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.status)
        layout.addWidget(self.tabs, stretch=1)

        translator.language_changed.connect(self.retranslate)
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self.signal_tool.update_view)
        self.retranslate()
        self.load_data()

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        tr = self._translator.translate
        self.folder_label.setText(tr("l4.data_folder", path=self.data_dir))
        self.folder_label.setToolTip(str(self.data_dir))
        self.generate_button.setText(tr("l4.generate"))
        self.to_l5_button.setText(tr("l4.to_l5"))
        self.to_l5_button.setToolTip(tr("l4.to_l5.tip"))
        self.load_button.setText(tr("l4.config.load"))
        self.save_button.setText(tr("l4.config.save"))
        self.tabs.setTabText(0, tr("l4.tab.signals"))
        self.tabs.setTabText(1, tr("l4.tab.images"))
        if not self.has_data():
            self.status.setText(tr("l4.no_data"))
        self.signal_tool.retranslate()
        self.image_tool.retranslate()

    def has_data(self) -> bool:
        """Tell whether the demo data folder contains a signal file."""
        return (self.data_dir / demo_data.SIGNALS_FILE).exists()

    def load_data(self) -> None:
        """Load the demo data into both tools, if it exists."""
        self._update_buttons()
        if not self.has_data():
            self.status.setVisible(True)
            return
        self.status.setVisible(False)
        self.signal_tool.load(self.data_dir / demo_data.SIGNALS_FILE)
        self.image_tool.load(self.data_dir / demo_data.IMAGES_DIR)

    def _update_buttons(self) -> None:
        idle = self.task is None
        self.generate_button.setEnabled(idle)
        self.to_l5_button.setEnabled(idle)

    def images_folder(self) -> Path | None:
        """Return the image folder shown in the *Images* tab."""
        return self.image_tool.folder

    def annotated_images(self) -> int:
        """Count the images of the *Images* tab that have a label file."""
        return sum(datasets.is_annotated(path) for path in self.image_tool.paths)

    def save_l5_dataset(self, name: str) -> Task | None:
        """Copy the images and labels of the *Images* tab into a new L5 dataset.

        The dataset is created at once (raises :class:`datasets.DatasetError`
        for a bad or used name); the images are copied in the background.
        """
        source = self.images_folder()
        if self.task is not None or source is None:
            return None
        folder = datasets.create_dataset(
            self.datasets_root, name, images.class_names(source)
        )

        def work(progress: Progress) -> tuple[int, int]:
            sources = images.list_images(source)
            added, skipped = datasets.import_images(folder, sources)
            progress(len(sources), len(sources))
            return len(added), skipped

        self.task = Task(work, self)
        self.task.succeeded.connect(
            lambda result: self._saved_l5_dataset(folder, *result)
        )
        self.task.failed.connect(self._failed)
        self.task.finished.connect(self._task_finished)
        self._update_buttons()
        self.status.setText(self._translator.translate("l4.to_l5.saving"))
        self.status.setVisible(True)
        self.task.start()
        return self.task

    def _ask_l5_dataset(self) -> None:
        tr = self._translator.translate
        if not self.annotated_images():
            QMessageBox.information(self, tr("l4.to_l5"), tr("l4.to_l5.empty"))
            return
        suggested = datasets.free_dataset_name(self.datasets_root, L5_DATASET_NAME)
        name, ok = QInputDialog.getText(
            self,
            tr("l4.to_l5"),
            tr("l4.to_l5.name", path=self.datasets_root),
            text=suggested,
        )
        if not ok or not name.strip():
            return
        try:
            self.save_l5_dataset(name)
        except datasets.DatasetError as error:
            QMessageBox.warning(self, tr("l4.to_l5"), tr(error.key))

    def _saved_l5_dataset(self, folder: Path, added: int, skipped: int) -> None:
        self.status.setText(
            self._translator.translate(
                "l4.to_l5.saved", name=folder.name, images=added, path=folder
            )
        )
        self.status.setVisible(True)

    def generate(self) -> Task | None:
        """Generate the demo data in the background, then load it."""
        if self.task is not None:
            return None
        out = self.data_dir

        def work(progress: Progress) -> demo_data.DemoSummary:
            return demo_data.generate(out, progress=progress)

        self.task = Task(work, self)
        self.task.progress.connect(self._show_progress)
        self.task.succeeded.connect(self._generated)
        self.task.failed.connect(self._failed)
        self.task.finished.connect(self._task_finished)
        self._update_buttons()
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.task.start()
        return self.task

    def _show_progress(self, done: int, total: int) -> None:
        self.progress.setMaximum(total)
        self.progress.setValue(done)

    def _generated(self, summary: demo_data.DemoSummary) -> None:
        self.load_data()
        self.status.setText(
            self._translator.translate(
                "l4.generated",
                rows=summary.rows,
                sessions=summary.sessions,
                images=summary.images,
            )
        )
        self.status.setVisible(True)

    def _failed(self, message: str) -> None:
        self.status.setText(self._translator.translate("l4.error", message=message))
        self.status.setVisible(True)

    def _task_finished(self) -> None:
        self.task = None
        self.progress.setVisible(False)
        self._update_buttons()

    def config(self) -> dict[str, Any]:
        """Return the configuration of both tools, as saved to JSON."""
        return {
            "semnale": self.signal_tool.config(),
            "imagini": self.image_tool.config(),
        }

    def set_config(self, config: dict[str, Any]) -> None:
        """Apply a configuration with ``semnale`` and ``imagini`` sections."""
        self.signal_tool.set_config(config.get("semnale", {}))
        self.image_tool.set_config(config.get("imagini", {}))

    def save_config(self, path: Path) -> None:
        """Write the configuration to a JSON file."""
        text = json.dumps(self.config(), indent=2, ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8")

    def load_config(self, path: Path) -> None:
        """Read and apply a JSON configuration file."""
        try:
            self.set_config(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, AttributeError) as error:
            self._failed(str(error))

    def _choose_config_to_load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, self._translator.translate("l4.config.load"), "", "JSON (*.json)"
        )
        if path:
            self.load_config(Path(path))

    def _choose_config_to_save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            self._translator.translate("l4.config.save"),
            "config_l4.json",
            "JSON (*.json)",
        )
        if path:
            self.save_config(Path(path))
