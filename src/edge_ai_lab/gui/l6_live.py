"""L6 live detection: a model exported from L5 on the USB camera or a video.

Frames are read and detected in a worker thread (:class:`CaptureWorker`);
the GUI thread only shows the annotated frame and the statistics, so the
window stays responsive even when detection is slower than the camera.
"""

import time
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QHideEvent, QImage, QPixmap, QResizeEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from edge_ai_lab import live_detection
from edge_ai_lab.i18n import Translator

CAMERAS = (0, 1, 2)
FILE_SOURCE = "file"
FPS_SMOOTHING = 0.9  # weight of the previous value in the displayed FPS


def breakable(path: Path) -> str:
    """Return the path with invisible break points after each separator.

    A word-wrapped label cannot break inside a long path; with zero-width
    spaces after the separators it wraps instead of being cut off.
    """
    zero_width_space = "\u200b"
    return (
        str(path)
        .replace("\\", "\\" + zero_width_space)
        .replace("/", "/" + zero_width_space)
    )


class CaptureWorker(QThread):
    """Read frames from a camera or file, detect, draw; until stopped."""

    frame_ready = pyqtSignal(object, object)  # type: ignore[call-arg]  # QImage, dict
    failed = pyqtSignal(str)  # type: ignore[call-arg]  # translation key

    def __init__(
        self,
        detector: live_detection.OnnxDetector,
        source: int | str,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.detector = detector
        self.source = source
        self._stopping = False

    def stop(self) -> None:
        """Ask the loop to end (it finishes the current frame)."""
        self._stopping = True

    def run(self) -> None:
        """Capture loop; called by Qt in the worker thread."""
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            self.failed.emit("l6.live.error.source")
            return
        is_file = isinstance(self.source, str)
        period = 1 / (capture.get(cv2.CAP_PROP_FPS) or 30) if is_file else 0.0
        fps = 0.0
        last = time.perf_counter()
        frames = 0
        try:
            while not self._stopping:
                ok, raw = capture.read()
                if not ok:
                    if is_file and frames:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # play in a loop
                        continue
                    self.failed.emit("l6.live.error.read")
                    return
                frames += 1
                frame = np.asarray(raw, np.uint8)
                found = self.detector(frame)
                drawn = live_detection.draw(frame, found, self.detector.names)
                rgb = cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)
                pixels = rgb.tobytes()  # kept alive until the copy below
                height, width = rgb.shape[:2]
                image = QImage(
                    pixels, width, height, 3 * width, QImage.Format.Format_RGB888
                ).copy()
                if is_file:  # a file is played at its own speed, like a camera
                    wait = period - (time.perf_counter() - last)
                    if wait > 0:
                        time.sleep(wait)
                now = time.perf_counter()
                current = 1 / max(now - last, 1e-6)
                fps = (
                    current
                    if frames == 1
                    else FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) * current
                )
                last = now
                names = [self.detector.class_name(int(c)) for c in found.classes]
                stats = {
                    "fps": fps,
                    "timing": self.detector.timing,
                    "objects": names,
                    "frames": frames,
                }
                self.frame_ready.emit(image, stats)
        finally:
            capture.release()


class VideoLabel(QLabel):
    """Shows the last frame scaled to the widget, keeping the aspect ratio."""

    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(320, 240)
        self.frame: QImage | None = None

    def set_frame(self, image: QImage) -> None:
        """Show a new frame."""
        self.frame = image
        self._show()

    def _show(self) -> None:
        if self.frame is not None:
            self.setPixmap(
                QPixmap.fromImage(self.frame).scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """Rescale the frame with the widget."""
        super().resizeEvent(event)
        self._show()


class LiveDetectionTool(QWidget):
    """Model and source choice, live video with detections and statistics."""

    def __init__(
        self,
        translator: Translator,
        models_dir: Path,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self.models_dir = models_dir
        self.worker: CaptureWorker | None = None
        self.detector: live_detection.OnnxDetector | None = None
        self.video_file: Path | None = None
        self._extra_models: list[Path] = []
        self._notice = ""  # the last state message shown

        self.model = QComboBox()
        self.refresh_button = QPushButton()
        self.refresh_button.clicked.connect(self.refresh_models)
        self.browse_button = QPushButton()
        self.browse_button.clicked.connect(self._browse_model)
        self.source = QComboBox()
        self.source.activated.connect(self._source_chosen)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.05, 0.95)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        self.conf.valueChanged.connect(self._conf_changed)
        self.start_button = QPushButton()
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton()
        self.stop_button.clicked.connect(self.stop)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        self.stats.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.video = VideoLabel()

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._labels = [QLabel() for _ in range(3)]
        # the list takes the whole row; long file names are elided, not widened
        self.model.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.model.setMinimumContentsLength(12)
        model_buttons = QHBoxLayout()
        model_buttons.addWidget(self.refresh_button)
        model_buttons.addWidget(self.browse_button)
        model_buttons.addStretch(1)
        form.addRow(self._labels[0], self.model)
        form.addRow("", model_buttons)
        form.addRow(self._labels[1], self.source)
        form.addRow(self._labels[2], self.conf)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addStretch(1)
        panel = QVBoxLayout()
        panel.addLayout(form)
        panel.addLayout(buttons)
        panel.addWidget(self.message)
        panel.addWidget(self.stats, stretch=1)
        side = QWidget()
        side.setLayout(panel)
        side.setFixedWidth(380)
        layout = QHBoxLayout(self)
        layout.addWidget(side)
        layout.addWidget(self.video, stretch=1)

        translator.language_changed.connect(self.retranslate)
        self.retranslate()
        self.refresh_models()

    # --- choices ---------------------------------------------------------------

    def refresh_models(self) -> None:
        """List the ONNX models of the L6 folder (newest first)."""
        current = self.model.currentData()
        self.model.clear()
        for path in live_detection.list_models(self.models_dir) + self._extra_models:
            self.model.addItem(path.name, str(path))
        index = self.model.findData(current)
        self.model.setCurrentIndex(max(index, 0) if self.model.count() else -1)
        self._update_state()

    def add_model(self, path: Path) -> None:
        """Offer a model from another folder and select it."""
        if path not in self._extra_models:
            self._extra_models.append(path)
        self.refresh_models()
        self.model.setCurrentIndex(self.model.findData(str(path)))

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._translator.translate("l6.live.browse"),
            str(self.models_dir),
            "ONNX (*.onnx)",
        )
        if path:
            self.add_model(Path(path))

    def set_video_file(self, path: Path) -> None:
        """Use a video file as the source."""
        self.video_file = path
        self._fill_sources()
        self.source.setCurrentIndex(self.source.findData(FILE_SOURCE))

    def _source_chosen(self, index: int) -> None:
        if self.source.itemData(index) == FILE_SOURCE and self.video_file is None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                self._translator.translate("l6.live.source.file"),
                str(self.models_dir.parent),
                "Video (*.mp4 *.avi *.mkv *.mov)",
            )
            if path:
                self.set_video_file(Path(path))
            else:
                self.source.setCurrentIndex(0)

    def _fill_sources(self) -> None:
        translate = self._translator.translate
        current = self.source.currentData()
        self.source.clear()
        for index in CAMERAS:
            self.source.addItem(translate("l6.live.source.camera", index=index), index)
        if self.video_file is not None:
            name = self.video_file.name
            self.source.addItem(
                translate("l6.live.source.this_file", name=name), FILE_SOURCE
            )
        else:
            self.source.addItem(translate("l6.live.source.file"), FILE_SOURCE)
        found = self.source.findData(current)
        self.source.setCurrentIndex(max(found, 0))

    def _conf_changed(self, value: float) -> None:
        if self.detector is not None:
            self.detector.conf = value  # read by the worker at the next frame

    # --- running ------------------------------------------------------------------

    @property
    def running(self) -> bool:
        """Return whether frames are being captured."""
        return self.worker is not None and self.worker.isRunning()

    def selected_source(self) -> int | str | None:
        """Return the camera index or the video file path."""
        data = self.source.currentData()
        if data == FILE_SOURCE:
            return str(self.video_file) if self.video_file else None
        return int(data) if data is not None else None

    def start(self) -> None:
        """Load the model and start the capture thread."""
        translate = self._translator.translate
        if self.running or not self.model.currentData():
            return
        source = self.selected_source()
        if source is None:
            return
        try:
            self.detector = live_detection.OnnxDetector(
                Path(str(self.model.currentData())), conf=self.conf.value()
            )
        except Exception as error:  # a broken or foreign file: tell the student
            self.message.setText(translate("l6.live.error.model", message=str(error)))
            return
        self.worker = CaptureWorker(self.detector, source, self)
        self.worker.frame_ready.connect(self._show_frame)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._update_state)
        self.message.setText(
            translate(
                "l6.live.running",
                model=self.model.currentText(),
                classes=", ".join(self.detector.names),
                size=self.detector.size,
            )
        )
        self.worker.start()
        self._update_state()

    def stop(self) -> None:
        """Stop capturing and wait for the thread to end."""
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(5000)
        self._update_state()

    def _show_frame(self, image: QImage, stats: dict[str, object]) -> None:
        self.video.set_frame(image)
        timing = stats["timing"]
        assert isinstance(timing, live_detection.Timing)
        objects = stats["objects"]
        assert isinstance(objects, list)
        counts: dict[str, int] = {}
        for name in objects:
            counts[name] = counts.get(name, 0) + 1
        self.stats.setText(
            self._translator.translate(
                "l6.live.stats",
                fps=f"{stats['fps']:.1f}",
                pre=f"{timing.pre:.1f}",
                inference=f"{timing.inference:.1f}",
                post=f"{timing.post:.1f}",
                total=f"{timing.total:.1f}",
                count=len(objects),
                objects=", ".join(f"{n} x{c}" for n, c in counts.items()) or "—",
            )
        )

    def _failed(self, key: str) -> None:
        self.message.setText(self._translator.translate(key))

    def _update_state(self) -> None:
        translate = self._translator.translate
        running = self.running
        has_model = self.model.count() > 0
        available = live_detection.onnxruntime_available()
        self.start_button.setEnabled(has_model and available and not running)
        self.stop_button.setEnabled(running)
        for widget in (
            self.model,
            self.source,
            self.refresh_button,
            self.browse_button,
        ):
            widget.setEnabled(not running)
        # what to do next; replaced by run messages (model loaded, errors)
        if not available:
            notice = translate("l6.live.no_onnxruntime")
        elif not has_model:
            notice = translate("l6.live.no_models", path=breakable(self.models_dir))
        else:
            notice = translate("l6.live.ready")
        if self.message.text() in ("", self._notice) and not running:
            self.message.setText(notice)
        self._notice = notice

    def retranslate(self) -> None:
        """Apply the current language."""
        translate = self._translator.translate
        for label, key in zip(
            self._labels,
            ("l6.live.model", "l6.live.source", "l6.live.conf"),
            strict=True,
        ):
            label.setText(translate(key))
        self.refresh_button.setText(translate("l6.live.refresh"))
        self.browse_button.setText(translate("l6.live.browse"))
        self.start_button.setText(translate("l6.live.start"))
        self.stop_button.setText(translate("l6.live.stop"))
        self._fill_sources()
        self.message.clear()
        self._update_state()

    def hideEvent(self, event: QHideEvent | None) -> None:
        """Stop capturing when the tab is left (the camera is freed)."""
        self.stop()
        super().hideEvent(event)
