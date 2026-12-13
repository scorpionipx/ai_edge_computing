"""L5 workbench: the student's own images, annotation, YOLO training, export.

One dataset bar (choose, create, import) above two tabs:

* *Annotate* – a LabelImg-style editor: image list, boxes on the image,
  classes with their colours and keyboard shortcuts. Every change is saved
  at once in the YOLO label file next to the image.
* *Train* – dataset summary, the train/validation split, the pretrained
  model (the lightest one is always suggested), the training parameters
  and the progress of the training, which runs in a separate process.
* *Export* – a trained model to ONNX in ``$LUCRU/L6/modele``, where the L6
  *Live detection* tab and the L6 guide's scripts find it.
"""

import json
import re
import sys
from pathlib import Path

from PyQt6.QtCore import QProcess, QProcessEnvironment, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QPixmap, QShortcut, QShowEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from edge_ai_lab import datasets, model_export, training, yolo_models
from edge_ai_lab.gui.annotation_canvas import AnnotationCanvas, class_color
from edge_ai_lab.gui.background import Progress, Task
from edge_ai_lab.i18n import Translator
from edge_ai_lab.preprocessing.images import IMAGE_TYPES, list_images

IMAGE_SIZES = (256, 320, 416, 640)
DEFAULT_IMAGE_SIZE = 320  # fast enough on the Raspberry Pi 5 CPU
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
METRIC_COLUMNS = {  # field of the PROGRESS report: column title key
    "epoch": "l5.col.epoch",
    "train_loss": "l5.col.train_loss",
    "val_loss": "l5.col.val_loss",
    "precision": "l5.col.precision",
    "recall": "l5.col.recall",
    "map50": "l5.col.map50",
    "map50_95": "l5.col.map50_95",
}


def clean_line(raw: str) -> str:
    r"""Return what a terminal would show for one output line.

    Progress bars redraw themselves with ``\r``; only the last state is kept.
    Colour codes are removed. Windows line ends (``\r\n``) are not redraws.
    """
    return ANSI.sub("", raw.rstrip("\r\n").split("\r")[-1]).rstrip()


def python_process(parent: QWidget, workdir: Path) -> QProcess:
    """Return a QProcess for a Python script with unbuffered UTF-8 output."""
    process = QProcess(parent)
    environment: QProcessEnvironment = QProcessEnvironment.systemEnvironment()
    environment.insert("PYTHONUNBUFFERED", "1")
    environment.insert("PYTHONIOENCODING", "utf-8")
    process.setProcessEnvironment(environment)
    process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
    process.setWorkingDirectory(str(workdir))
    return process


def run_setting(run: Path, key: str) -> str | None:
    """Return a value of a training run's ``args.yaml`` (simple ``key: value``)."""
    path = run / "args.yaml"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition(":")
        if name.strip() == key:
            return value.strip().strip("'\"") or None
    return None


def best_map(run: Path) -> float | None:
    """Return the best validation mAP50-95 recorded in ``results.csv``."""
    path = run / "results.csv"
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return None
    header = [h.strip() for h in lines[0].split(",")]
    if "metrics/mAP50-95(B)" not in header:
        return None
    column = header.index("metrics/mAP50-95(B)")
    values = [float(row.split(",")[column]) for row in lines[1:] if row.strip()]
    return max(values) if values else None


def list_runs(runs_dir: Path) -> list[Path]:
    """Return the training runs that produced a ``best.pt``, newest first."""
    if not runs_dir.is_dir():
        return []
    runs = [p for p in runs_dir.iterdir() if (p / "weights" / "best.pt").is_file()]
    return sorted(
        runs, key=lambda p: (p / "weights" / "best.pt").stat().st_mtime, reverse=True
    )


def _error_text(translator: Translator, error: datasets.DatasetError) -> str:
    return translator.translate(
        error.key, **{k: str(v) for k, v in error.details.items()}
    )


class DatasetBar(QWidget):
    """Choose the current dataset, create one or import images into it."""

    dataset_changed = pyqtSignal()  # type: ignore[call-arg]
    images_added = pyqtSignal()  # type: ignore[call-arg]

    def __init__(
        self, translator: Translator, root: Path, l4_images: Path | None = None
    ):
        super().__init__()
        self._translator = translator
        self.root = root
        self.l4_images = l4_images  # the L4 demo images: the dialogs open there
        self.label = QLabel()
        self.combo = QComboBox()
        self.combo.setMinimumWidth(180)
        self.combo.currentIndexChanged.connect(lambda _: self.dataset_changed.emit())
        self.new_button = QPushButton()
        self.new_button.clicked.connect(self._ask_new)
        self.add_files_button = QPushButton()
        self.add_files_button.clicked.connect(self._ask_files)
        self.add_folder_button = QPushButton()
        self.add_folder_button.clicked.connect(self._ask_folder)
        self.location = QLabel()
        self.location.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in (self.label, self.combo, self.new_button):
            layout.addWidget(widget)
        layout.addWidget(self.add_files_button)
        layout.addWidget(self.add_folder_button)
        layout.addWidget(self.location, stretch=1)
        self.reload()

    @property
    def folder(self) -> Path | None:
        """Return the folder of the current dataset."""
        name = self.combo.currentData()
        return self.root / str(name) if name else None

    def reload(self, select: str | None = None) -> None:
        """Re-read the datasets, keeping or changing the selection."""
        select = select or self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        for name in datasets.list_datasets(self.root):
            self.combo.addItem(name, name)
        index = self.combo.findData(select)
        self.combo.setCurrentIndex(max(index, 0) if self.combo.count() else -1)
        self.combo.blockSignals(False)
        has_dataset = self.folder is not None
        self.add_files_button.setEnabled(has_dataset)
        self.add_folder_button.setEnabled(has_dataset)
        self.location.setText(str(self.folder) if self.folder else "")
        self.dataset_changed.emit()

    def refresh(self) -> None:
        """Re-read the datasets if some were added or removed elsewhere (L4)."""
        names = [self.combo.itemData(i) for i in range(self.combo.count())]
        if names != datasets.list_datasets(self.root):
            self.reload()

    def create_dataset(self, name: str, classes: list[str]) -> Path:
        """Create a dataset and make it current (raises DatasetError)."""
        folder = datasets.create_dataset(self.root, name, classes)
        self.reload(select=folder.name)
        return folder

    def add_images(self, sources: list[Path]) -> tuple[int, int]:
        """Import images into the current dataset; return (added, skipped)."""
        if self.folder is None:
            return 0, len(sources)
        added, skipped = datasets.import_images(self.folder, sources)
        if added:
            self.images_added.emit()
        return len(added), skipped

    def _ask_new(self) -> None:
        tr = self._translator.translate
        name, ok = QInputDialog.getText(self, tr("l5.new"), tr("l5.new.name"))
        if not ok or not name.strip():
            return
        text, ok = QInputDialog.getText(self, tr("l5.new"), tr("l5.new.classes"))
        classes = [c for c in re.split(r"[,\s]+", text) if c] if ok else []
        try:
            self.create_dataset(name, list(dict.fromkeys(classes)))
        except datasets.DatasetError as error:
            QMessageBox.warning(
                self, tr("l5.new"), _error_text(self._translator, error)
            )

    def start_folder(self) -> str:
        """Return where the import dialogs open: the L4 data, if generated."""
        if self.l4_images is None:
            return ""
        for folder in (self.l4_images, self.l4_images.parent):
            if folder.is_dir():
                return str(folder)
        return ""  # nothing generated in L4 yet: the system's default

    def _ask_files(self) -> None:
        tr = self._translator.translate
        patterns = " ".join(f"*{t}" for t in sorted(IMAGE_TYPES))
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            tr("l5.add_files"),
            self.start_folder(),
            f"{tr('l5.images_filter')} ({patterns})",
        )
        if paths:
            self._report(*self.add_images([Path(p) for p in paths]))

    def _ask_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, self._translator.translate("l5.add_folder"), self.start_folder()
        )
        if folder:
            self._report(*self.add_images(list_images(Path(folder))))

    def _report(self, added: int, skipped: int) -> None:
        QMessageBox.information(
            self,
            self._translator.translate("l5.add_files"),
            self._translator.translate("l5.imported", added=added, skipped=skipped),
        )

    def retranslate(self) -> None:
        """Apply the current language."""
        tr = self._translator.translate
        self.label.setText(tr("l5.dataset"))
        self.new_button.setText(tr("l5.new"))
        self.add_files_button.setText(tr("l5.add_files"))
        self.add_folder_button.setText(tr("l5.add_folder"))
        if self.l4_images is not None:
            tip = tr("l5.add_folder.tip", path=self.l4_images)
            self.add_folder_button.setToolTip(tip)
            self.add_files_button.setToolTip(tip)


class AnnotateTab(QWidget):
    """Image list, annotation canvas, classes and boxes."""

    annotations_changed = pyqtSignal()  # type: ignore[call-arg]

    def __init__(self, translator: Translator, bar: DatasetBar):
        super().__init__()
        self._translator = translator
        self._bar = bar
        self.images: list[Path] = []
        self.current = -1
        self.classes: list[str] = []

        self.images_label = QLabel()
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self.open_image)
        self.canvas = AnnotationCanvas()
        self.canvas.boxes_changed.connect(self._boxes_changed)
        self.canvas.selection_changed.connect(self._selection_changed)
        self.previous_button = QPushButton()
        self.previous_button.clicked.connect(lambda: self.step(-1))
        self.next_button = QPushButton()
        self.next_button.clicked.connect(lambda: self.step(1))
        self.empty_button = QPushButton()
        self.empty_button.clicked.connect(self.mark_empty)
        self.delete_box_button = QPushButton()
        self.delete_box_button.clicked.connect(self.canvas.delete_selected)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.state = QLabel()

        self.classes_label = QLabel()
        self.class_list = QListWidget()
        self.class_list.currentRowChanged.connect(self._class_chosen)
        self.add_class_button = QPushButton()
        self.add_class_button.clicked.connect(self._ask_add_class)
        self.rename_class_button = QPushButton()
        self.rename_class_button.clicked.connect(self._ask_rename_class)
        self.remove_class_button = QPushButton()
        self.remove_class_button.clicked.connect(self._remove_class)
        self.boxes_label = QLabel()
        self.box_list = QListWidget()
        self.box_list.currentRowChanged.connect(self.canvas.select)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.images_label)
        left_layout.addWidget(self.image_list)
        centre = QWidget()
        centre_layout = QVBoxLayout(centre)
        centre_layout.addWidget(self.canvas, stretch=1)
        buttons = QHBoxLayout()
        for button in (
            self.previous_button,
            self.next_button,
            self.empty_button,
            self.delete_box_button,
        ):
            buttons.addWidget(button)
        buttons.addWidget(self.state, stretch=1)
        centre_layout.addLayout(buttons)
        centre_layout.addWidget(self.hint)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(self.classes_label)
        right_layout.addWidget(self.class_list)
        class_buttons = QHBoxLayout()
        for button in (
            self.add_class_button,
            self.rename_class_button,
            self.remove_class_button,
        ):
            class_buttons.addWidget(button)
        right_layout.addLayout(class_buttons)
        right_layout.addWidget(self.boxes_label)
        right_layout.addWidget(self.box_list)
        splitter = QSplitter()
        for widget, width in ((left, 200), (centre, 700), (right, 240)):
            splitter.addWidget(widget)
            widget.setMinimumWidth(width // 2 if widget is not centre else 320)
        splitter.setSizes([200, 700, 240])
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

        context = Qt.ShortcutContext.WidgetWithChildrenShortcut
        for keys, action in (
            ("D", lambda: self.step(1)),
            ("A", lambda: self.step(-1)),
            ("Delete", self.canvas.delete_selected),
            ("E", self.mark_empty),
        ):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(context)
            shortcut.activated.connect(action)
        for digit in range(1, 10):
            shortcut = QShortcut(QKeySequence(str(digit)), self)
            shortcut.setContext(context)
            shortcut.activated.connect(
                lambda d=digit: (
                    self.class_list.setCurrentRow(d - 1)
                    if d <= len(self.classes)
                    else None
                )
            )

        bar.dataset_changed.connect(self.load_dataset)
        bar.images_added.connect(self.load_dataset)
        self.load_dataset()

    # --- dataset ----------------------------------------------------------------

    def load_dataset(self) -> None:
        """Show the images and classes of the current dataset."""
        folder = self._bar.folder
        keep = (
            self.images[self.current].name
            if 0 <= self.current < len(self.images)
            else None
        )
        self.images = list_images(folder) if folder else []
        self.classes = datasets.read_classes(folder) if folder else []
        self._fill_classes()
        self.image_list.blockSignals(True)
        self.image_list.clear()
        for _ in self.images:
            self.image_list.addItem(QListWidgetItem())
        self.image_list.blockSignals(False)
        self._refresh_image_items()
        self.current = -1
        names = [p.name for p in self.images]
        start = names.index(keep) if keep in names else 0
        if self.images:
            self.image_list.setCurrentRow(start)
        else:
            self.canvas.set_image(None, [])
            self._fill_boxes()
        self._update_enabled()

    def _refresh_image_items(self) -> None:
        for row, path in enumerate(self.images):
            item = self.image_list.item(row)
            if item is not None:
                mark = "✓" if datasets.is_annotated(path) else "·"
                item.setText(f"{mark} {path.name}")
        done = sum(datasets.is_annotated(p) for p in self.images)
        self.images_label.setText(
            self._translator.translate(
                "l5.annotated_count", done=done, total=len(self.images)
            )
        )

    def _update_enabled(self) -> None:
        has_image = 0 <= self.current < len(self.images)
        has_dataset = self._bar.folder is not None
        for button in (self.empty_button, self.previous_button, self.next_button):
            button.setEnabled(has_image)
        self.delete_box_button.setEnabled(self.canvas.selected >= 0)
        self.add_class_button.setEnabled(has_dataset)
        selected_class = self.class_list.currentRow() >= 0
        self.rename_class_button.setEnabled(selected_class)
        self.remove_class_button.setEnabled(selected_class)

    # --- images ------------------------------------------------------------------

    def open_image(self, row: int) -> None:
        """Show image ``row`` with its boxes."""
        if not 0 <= row < len(self.images):
            return
        self.current = row
        path = self.images[row]
        pixmap = QPixmap(str(path))
        self.canvas.set_image(
            None if pixmap.isNull() else pixmap,
            datasets.read_rows(datasets.label_path(path)),
        )
        self._fill_boxes()
        self._show_state()
        self._update_enabled()

    def step(self, delta: int) -> None:
        """Go to the previous or next image."""
        row = self.current + delta
        if 0 <= row < len(self.images):
            self.image_list.setCurrentRow(row)

    def save(self) -> None:
        """Write the boxes of the current image to its label file."""
        if not 0 <= self.current < len(self.images):
            return
        path = self.images[self.current]
        datasets.write_rows(datasets.label_path(path), self.canvas.rows())
        self._refresh_image_items()
        self._show_state()
        self.annotations_changed.emit()

    def mark_empty(self) -> None:
        """Save the current image as having no objects (a background image)."""
        if 0 <= self.current < len(self.images):
            self.canvas.set_image(self.canvas.pixmap, [])
            self.save()
            self._fill_boxes()

    def _show_state(self) -> None:
        tr = self._translator.translate
        if not 0 <= self.current < len(self.images):
            self.state.setText("")
            return
        path = self.images[self.current]
        if not datasets.is_annotated(path):
            key = "l5.state.new"
        elif self.canvas.boxes:
            key = "l5.state.saved"
        else:
            key = "l5.state.background"
        self.state.setText(tr(key, boxes=len(self.canvas.boxes)))

    def _boxes_changed(self) -> None:
        self.save()
        self._fill_boxes()

    def _fill_boxes(self) -> None:
        self.box_list.blockSignals(True)
        self.box_list.clear()
        for box in self.canvas.boxes:
            name = self.classes[box.cls] if 0 <= box.cls < len(self.classes) else "?"
            row = box.to_row()
            item = QListWidgetItem(f"{name}  {row[3] * 100:.0f}x{row[4] * 100:.0f} %")
            item.setForeground(class_color(box.cls))
            self.box_list.addItem(item)
        self.box_list.setCurrentRow(self.canvas.selected)
        self.box_list.blockSignals(False)
        self._update_enabled()

    def _selection_changed(self, index: int) -> None:
        self.box_list.blockSignals(True)
        self.box_list.setCurrentRow(index)
        self.box_list.blockSignals(False)
        if index >= 0:
            self.class_list.blockSignals(True)
            self.class_list.setCurrentRow(self.canvas.boxes[index].cls)
            self.class_list.blockSignals(False)
        self._update_enabled()

    # --- classes -----------------------------------------------------------------

    def _fill_classes(self) -> None:
        current = max(self.class_list.currentRow(), 0)
        self.class_list.blockSignals(True)
        self.class_list.clear()
        for index, name in enumerate(self.classes):
            item = QListWidgetItem(f"{index + 1}  {name}" if index < 9 else name)
            item.setForeground(class_color(index))
            self.class_list.addItem(item)
        self.class_list.setCurrentRow(min(current, len(self.classes) - 1))
        self.class_list.blockSignals(False)
        self.canvas.class_names = self.classes
        self.canvas.current_class = max(self.class_list.currentRow(), 0)
        self.canvas.update()

    def _class_chosen(self, row: int) -> None:
        if row < 0:
            return
        self.canvas.current_class = row
        self.canvas.set_selected_class(row)
        self._update_enabled()

    def add_class(self, name: str) -> None:
        """Add a class to the dataset (raises DatasetError)."""
        if self._bar.folder is None:
            return
        self.classes = datasets.add_class(self._bar.folder, name)
        self._fill_classes()
        self.class_list.setCurrentRow(len(self.classes) - 1)
        self.annotations_changed.emit()

    def _ask_add_class(self) -> None:
        tr = self._translator.translate
        name, ok = QInputDialog.getText(self, tr("l5.class.add"), tr("l5.class.name"))
        if ok and name.strip():
            try:
                self.add_class(name)
            except datasets.DatasetError as error:
                QMessageBox.warning(
                    self, tr("l5.class.add"), _error_text(self._translator, error)
                )

    def _ask_rename_class(self) -> None:
        tr = self._translator.translate
        row = self.class_list.currentRow()
        if self._bar.folder is None or row < 0:
            return
        name, ok = QInputDialog.getText(
            self, tr("l5.class.rename"), tr("l5.class.name"), text=self.classes[row]
        )
        if ok and name.strip() and name.strip() != self.classes[row]:
            try:
                self.classes = datasets.rename_class(self._bar.folder, row, name)
            except datasets.DatasetError as error:
                QMessageBox.warning(
                    self, tr("l5.class.rename"), _error_text(self._translator, error)
                )
            self._fill_classes()
            self._fill_boxes()
            self.annotations_changed.emit()

    def _remove_class(self) -> None:
        tr = self._translator.translate
        row = self.class_list.currentRow()
        if self._bar.folder is None or row < 0:
            return
        try:
            self.classes = datasets.remove_class(self._bar.folder, row)
        except datasets.DatasetError as error:
            QMessageBox.warning(
                self, tr("l5.class.remove"), _error_text(self._translator, error)
            )
            return
        self.load_dataset()
        self.annotations_changed.emit()

    def retranslate(self) -> None:
        """Apply the current language."""
        tr = self._translator.translate
        self.previous_button.setText(tr("l5.previous"))
        self.next_button.setText(tr("l5.next"))
        self.empty_button.setText(tr("l5.no_objects"))
        self.delete_box_button.setText(tr("l5.delete_box"))
        self.hint.setText(tr("l5.hint"))
        self.classes_label.setText(tr("l5.classes"))
        self.add_class_button.setText(tr("l5.class.add"))
        self.rename_class_button.setText(tr("l5.class.rename"))
        self.remove_class_button.setText(tr("l5.class.remove"))
        self.boxes_label.setText(tr("l5.boxes"))
        self._refresh_image_items()
        self._show_state()


class TrainTab(QWidget):
    """Dataset summary, split, model choice and training."""

    training_finished = pyqtSignal()  # type: ignore[call-arg]

    def __init__(
        self, translator: Translator, bar: DatasetBar, runs_dir: Path, models_dir: Path
    ):
        super().__init__()
        self._translator = translator
        self._bar = bar
        self.runs_dir = runs_dir
        self.models_dir = models_dir
        self.process: QProcess | None = None
        self.result: dict[str, object] | None = None
        self._download: Task | None = None
        self._buffer = ""

        self.summary_group = QGroupBox()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        QVBoxLayout(self.summary_group).addWidget(self.summary)

        self.split_group = QGroupBox()
        self.val_percent = QSpinBox()
        self.val_percent.setRange(5, 50)
        self.val_percent.setValue(20)
        self.val_percent.setSuffix(" %")
        self.test_percent = QSpinBox()
        self.test_percent.setRange(0, 30)
        self.test_percent.setSuffix(" %")
        self.seed = QSpinBox()
        self.seed.setRange(0, 9999)
        self.split_button = QPushButton()
        self.split_button.clicked.connect(self.split)
        self.split_result = QLabel()
        self.split_result.setWordWrap(True)
        split_form = QFormLayout(self.split_group)
        self._split_labels = [QLabel() for _ in range(3)]
        for label, field in zip(
            self._split_labels,
            (self.val_percent, self.test_percent, self.seed),
            strict=True,
        ):
            split_form.addRow(label, field)
        split_form.addRow(self.split_button)
        split_form.addRow(self.split_result)

        self.model_group = QGroupBox()
        self.model = QComboBox()
        self.model.currentIndexChanged.connect(self._model_chosen)
        self.model_hint = QLabel()
        self.model_hint.setWordWrap(True)
        self.download_button = QPushButton()
        self.download_button.clicked.connect(self.download_models)
        self.download_state = QLabel()
        self.download_state.setWordWrap(True)
        model_layout = QVBoxLayout(self.model_group)
        model_layout.addWidget(self.model)
        model_layout.addWidget(self.model_hint)
        model_layout.addWidget(self.download_button)
        model_layout.addWidget(self.download_state)

        self.params_group = QGroupBox()
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 300)
        self.epochs.setValue(30)
        self.image_size = QComboBox()
        for size in IMAGE_SIZES:
            self.image_size.addItem(str(size), size)
        self.image_size.setCurrentIndex(IMAGE_SIZES.index(DEFAULT_IMAGE_SIZE))
        self.batch = QSpinBox()
        self.batch.setRange(1, 64)
        self.batch.setValue(16)
        self.patience = QSpinBox()
        self.patience.setRange(0, 100)
        self.patience.setValue(10)
        params_form = QFormLayout(self.params_group)
        self._param_labels = [QLabel() for _ in range(4)]
        editors: tuple[QWidget, ...] = (
            self.epochs,
            self.image_size,
            self.batch,
            self.patience,
        )
        for label, editor in zip(self._param_labels, editors, strict=True):
            params_form.addRow(label, editor)

        self.start_button = QPushButton()
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton()
        self.stop_button.clicked.connect(self.stop)
        self.progress = QProgressBar()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.table = QTableWidget(0, len(METRIC_COLUMNS))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)  # type: ignore[union-attr]
        self.table.horizontalHeader().setSectionResizeMode(  # type: ignore[union-attr]
            QHeaderView.ResizeMode.Stretch
        )
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        for group in (
            self.summary_group,
            self.split_group,
            self.model_group,
            self.params_group,
        ):
            settings_layout.addWidget(group)
        settings_layout.addStretch(1)
        settings.setFixedWidth(360)
        run = QWidget()
        run_layout = QVBoxLayout(run)
        run_layout.setContentsMargins(0, 0, 0, 0)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.progress, stretch=1)
        run_layout.addLayout(buttons)
        run_layout.addWidget(self.status)
        run_layout.addWidget(self.table, stretch=2)
        run_layout.addWidget(self.log, stretch=1)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(settings)
        layout.addWidget(run, stretch=1)

        bar.dataset_changed.connect(self.refresh)
        bar.images_added.connect(self.refresh)
        self._fill_models()
        self.refresh()

    # --- dataset -----------------------------------------------------------------

    def refresh(self) -> None:
        """Update the summary and what can be done now."""
        tr = self._translator.translate
        folder = self._bar.folder
        if folder is None:
            self.summary.setText(tr("l5.summary.none"))
        else:
            summary = datasets.summarize(folder)
            classes = datasets.read_classes(folder)
            lines = [
                tr(
                    "l5.summary",
                    images=summary.images,
                    annotated=summary.annotated,
                    background=summary.background,
                    missing=summary.unannotated,
                )
            ]
            lines += [f"  {name}: {summary.boxes[i]}" for i, name in enumerate(classes)]
            if summary.invalid:
                lines.append(
                    tr("l5.summary.invalid", rows=", ".join(summary.invalid[:5]))
                )
            yaml = datasets.data_yaml(folder)
            if yaml is not None:
                lines.append(tr("l5.summary.split", path=str(yaml)))
            self.summary.setText("\n".join(lines))
        self._update_enabled()

    def split(self) -> dict[str, int] | None:
        """Split the annotated images into train/val(/test)."""
        folder = self._bar.folder
        if folder is None:
            return None
        try:
            counts = datasets.make_split(
                folder,
                self.val_percent.value() / 100,
                self.test_percent.value() / 100,
                self.seed.value(),
            )
        except datasets.DatasetError as error:
            self.split_result.setText(_error_text(self._translator, error))
            return None
        self.split_result.setText(self._translator.translate("l5.split.done", **counts))
        self.refresh()
        return counts

    # --- models ----------------------------------------------------------------------

    def _fill_models(self) -> None:
        tr = self._translator.translate
        current = self.model.currentData() or yolo_models.lightest().file
        suggested = yolo_models.lightest()
        self.model.blockSignals(True)
        self.model.clear()
        for model in yolo_models.by_weight():
            text = tr(
                "l5.model.item",
                name=model.name,
                params=f"{model.params_m:.1f}",
                size=f"{model.download_mb:.0f}",
            )
            if model == suggested:
                text += " – " + tr("l5.model.suggested")
            if not yolo_models.is_downloaded(model, self.models_dir):
                text += " – " + tr("l5.model.missing")
            self.model.addItem(text, model.file)
        self.model.setCurrentIndex(max(self.model.findData(current), 0))
        self.model.blockSignals(False)
        self._model_chosen()

    @property
    def selected_model(self) -> yolo_models.YoloModel:
        """Return the model chosen in the list."""
        return yolo_models.find(str(self.model.currentData())) or yolo_models.lightest()

    def _model_chosen(self) -> None:
        tr = self._translator.translate
        model = self.selected_model
        suggested = yolo_models.lightest()
        if model == suggested:
            self.model_hint.setText(tr("l5.model.hint", name=suggested.name))
        else:
            ratio = model.params_m / suggested.params_m
            self.model_hint.setText(
                tr(
                    "l5.model.heavier",
                    name=model.name,
                    ratio=f"{ratio:.0f}" if ratio >= 1.5 else "1",
                    suggested=suggested.name,
                )
            )
        missing = [
            m.name
            for m in yolo_models.MODELS
            if not yolo_models.is_downloaded(m, self.models_dir)
        ]
        self.download_state.setText(
            tr("l5.model.folder", path=str(self.models_dir))
            + (
                "\n" + tr("l5.model.missing_list", names=", ".join(missing))
                if missing
                else ""
            )
        )
        self._update_enabled()

    def download_models(self) -> None:
        """Download the missing models in the background."""
        if not yolo_models.ultralytics_available():
            self.download_state.setText(self._translator.translate("l5.no_ultralytics"))
            return
        missing = [
            m
            for m in yolo_models.MODELS
            if not yolo_models.is_downloaded(m, self.models_dir)
        ]

        def work(progress: Progress) -> object:
            return yolo_models.download(missing, self.models_dir, log=lambda _: None)

        self._download = Task(work, self)
        self._download.succeeded.connect(lambda _: self._downloaded(""))
        self._download.failed.connect(self._downloaded)
        self.download_button.setEnabled(False)
        self.download_state.setText(self._translator.translate("l5.model.downloading"))
        self._download.start()

    def _downloaded(self, error: str) -> None:
        self._download = None
        self._fill_models()
        if error:
            self.download_state.setText(
                self._translator.translate("l5.error", message=error)
            )

    # --- training ---------------------------------------------------------------------

    @property
    def running(self) -> bool:
        """Return whether a training process is running."""
        return (
            self.process is not None
            and self.process.state() != QProcess.ProcessState.NotRunning
        )

    def _update_enabled(self) -> None:
        folder = self._bar.folder
        idle = not self.running
        self.split_button.setEnabled(folder is not None and idle)
        model_ready = yolo_models.is_downloaded(self.selected_model, self.models_dir)
        self.start_button.setEnabled(
            idle
            and folder is not None
            and datasets.data_yaml(folder) is not None
            and model_ready
        )
        self.stop_button.setEnabled(not idle)
        self.download_button.setEnabled(
            self._download is None
            and not all(
                yolo_models.is_downloaded(m, self.models_dir)
                for m in yolo_models.MODELS
            )
        )
        inputs: tuple[QWidget, ...] = (
            self.model,
            self.epochs,
            self.image_size,
            self.batch,
            self.patience,
        )
        for widget in inputs:
            widget.setEnabled(idle)

    def command(self) -> list[str]:
        """Return the arguments of the training process (after the interpreter)."""
        folder = self._bar.folder
        assert folder is not None
        yaml = datasets.data_yaml(folder)
        assert yaml is not None
        return [
            str(Path(training.__file__)),
            "--data",
            str(yaml),
            "--model",
            str(yolo_models.model_path(self.selected_model, self.models_dir)),
            "--out",
            str(self.runs_dir),
            "--name",
            f"{folder.name}_{self.selected_model.name.lower()}",
            "--epochs",
            str(self.epochs.value()),
            "--imgsz",
            str(self.image_size.currentData()),
            "--batch",
            str(self.batch.value()),
            "--patience",
            str(self.patience.value()),
        ]

    def start(self, program: str | None = None) -> None:
        """Start training in a separate Python process."""
        if self.running or not self.start_button.isEnabled():
            return
        self.result = None
        self._buffer = ""
        self.table.setRowCount(0)
        self.log.clear()
        self.progress.setRange(0, self.epochs.value())
        self.progress.setValue(0)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        process = python_process(self, self.runs_dir)
        process.readyReadStandardOutput.connect(self._read_output)
        process.finished.connect(self._finished)
        self.process = process
        self.status.setText(
            self._translator.translate(
                "l5.train.started",
                model=self.selected_model.name,
                dataset=self._bar.combo.currentText(),
            )
        )
        process.start(program or sys.executable, self.command())
        self._update_enabled()

    def stop(self) -> None:
        """End the training process."""
        if self.running and self.process is not None:
            self.process.kill()

    def _read_output(self) -> None:
        if self.process is None:
            return
        data = bytes(self.process.readAllStandardOutput().data())
        self._buffer += data.decode("utf-8", errors="replace")
        *lines, self._buffer = self._buffer.split("\n")
        for raw in lines:
            line = clean_line(raw)
            self.handle_line(line)

    def handle_line(self, line: str) -> None:
        """Interpret one line printed by the training process."""
        if line.startswith(training.PROGRESS):
            report = json.loads(line[len(training.PROGRESS) :])
            row = self.table.rowCount()
            self.table.insertRow(row)
            for column, key in enumerate(METRIC_COLUMNS):
                value = report.get(key, "")
                text = f"{value:.3f}" if isinstance(value, float) else str(value)
                self.table.setItem(row, column, QTableWidgetItem(text))
            self.table.scrollToBottom()
            self.progress.setMaximum(int(report["epochs"]))
            self.progress.setValue(int(report["epoch"]))
        elif line.startswith(training.DONE):
            self.result = json.loads(line[len(training.DONE) :])
        elif line:
            self.log.appendPlainText(line)

    def _finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._read_output()  # what arrived after the last readyRead
        if self._buffer:
            self.handle_line(clean_line(self._buffer))
            self._buffer = ""
        tr = self._translator.translate
        if self.result is not None:
            self.status.setText(
                tr(
                    "l5.train.done",
                    best=self.result["best"],
                    map50=self.result.get("map50", "-"),
                    map50_95=self.result.get("map50_95", "-"),
                )
            )
            self.progress.setValue(self.progress.maximum())
            self.training_finished.emit()
        elif status == QProcess.ExitStatus.CrashExit:
            self.status.setText(tr("l5.train.stopped"))
        else:
            self.status.setText(tr("l5.train.failed", code=code))
        self._update_enabled()

    def retranslate(self) -> None:
        """Apply the current language."""
        tr = self._translator.translate
        self.summary_group.setTitle(tr("l5.group.dataset"))
        self.split_group.setTitle(tr("l5.group.split"))
        self.model_group.setTitle(tr("l5.group.model"))
        self.params_group.setTitle(tr("l5.group.params"))
        for label, key in zip(
            self._split_labels,
            ("l5.split.val", "l5.split.test", "l5.split.seed"),
            strict=True,
        ):
            label.setText(tr(key))
        self.split_button.setText(tr("l5.split"))
        for label, key in zip(
            self._param_labels,
            (
                "l5.param.epochs",
                "l5.param.imgsz",
                "l5.param.batch",
                "l5.param.patience",
            ),
            strict=True,
        ):
            label.setText(tr(key))
        self.download_button.setText(tr("l5.model.download"))
        self.start_button.setText(tr("l5.train.start"))
        self.stop_button.setText(tr("l5.train.stop"))
        self.table.setHorizontalHeaderLabels(
            [tr(key) for key in METRIC_COLUMNS.values()]
        )
        self._fill_models()
        self.refresh()


class ExportTab(QWidget):
    """Export a trained model to ONNX into the L6 models folder."""

    exported = pyqtSignal(object)  # type: ignore[call-arg]  # list of paths

    def __init__(self, translator: Translator, runs_dir: Path, out_dir: Path):
        super().__init__()
        self._translator = translator
        self.runs_dir = runs_dir
        self.out_dir = out_dir
        self.process: QProcess | None = None
        self.files: list[Path] = []
        self._buffer = ""

        self.runs_label = QLabel()
        self.runs = QListWidget()
        self.runs.currentRowChanged.connect(lambda _: self._update_enabled())
        self.int8 = QCheckBox()
        self.export_button = QPushButton()
        self.export_button.clicked.connect(lambda: self.export())
        self.destination = QLabel()
        self.destination.setWordWrap(True)
        self.destination.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(300)
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.runs_label)
        layout.addWidget(self.runs, stretch=1)
        row = QHBoxLayout()
        row.addWidget(self.int8)
        row.addStretch(1)
        row.addWidget(self.export_button)
        layout.addLayout(row)
        layout.addWidget(self.destination)
        layout.addWidget(self.status)
        layout.addWidget(self.log, stretch=1)
        self.refresh()

    @property
    def running(self) -> bool:
        """Return whether an export is running."""
        return (
            self.process is not None
            and self.process.state() != QProcess.ProcessState.NotRunning
        )

    @property
    def selected_run(self) -> Path | None:
        """Return the training run chosen in the list."""
        item = self.runs.currentItem()
        return Path(str(item.data(Qt.ItemDataRole.UserRole))) if item else None

    def refresh(self) -> None:
        """List the training runs, newest first."""
        translate = self._translator.translate
        current = self.selected_run
        self.runs.clear()
        for run in list_runs(self.runs_dir):
            score = best_map(run)
            text = translate(
                "l5.export.run",
                name=run.name,
                imgsz=run_setting(run, "imgsz") or "?",
                map=f"{score:.3f}" if score is not None else "-",
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, str(run))
            self.runs.addItem(item)
            if run == current:
                self.runs.setCurrentItem(item)
        if self.runs.currentRow() < 0 and self.runs.count():
            self.runs.setCurrentRow(0)
        self._update_enabled()

    def _update_enabled(self) -> None:
        self.export_button.setEnabled(
            self.selected_run is not None and not self.running
        )
        self.runs.setEnabled(not self.running)
        self.int8.setEnabled(not self.running)

    def command(self) -> list[str]:
        """Return the arguments of the export process (after the interpreter)."""
        run = self.selected_run
        assert run is not None
        arguments = [
            str(Path(model_export.__file__)),
            "--model",
            str(run / "weights" / "best.pt"),
            "--out",
            str(self.out_dir),
            "--name",
            run.name,
            "--imgsz",
            run_setting(run, "imgsz") or "320",
        ]
        data = run_setting(run, "data")
        if self.int8.isChecked() and data:
            arguments += ["--int8", "--data", data]
        return arguments

    def export(self, program: str | None = None) -> None:
        """Start the export in a separate Python process."""
        if self.running or self.selected_run is None:
            return
        self.files = []
        self._buffer = ""
        self.log.clear()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        process = python_process(self, self.out_dir)
        process.readyReadStandardOutput.connect(self._read_output)
        process.finished.connect(self._finished)
        self.process = process
        self.status.setText(
            self._translator.translate("l5.export.started", name=self.selected_run.name)
        )
        process.start(program or sys.executable, self.command())
        self._update_enabled()

    def _read_output(self) -> None:
        if self.process is None:
            return
        data = bytes(self.process.readAllStandardOutput().data())
        self._buffer += data.decode("utf-8", errors="replace")
        *lines, self._buffer = self._buffer.split("\n")
        for raw in lines:
            self.handle_line(clean_line(raw))

    def handle_line(self, line: str) -> None:
        """Interpret one line printed by the export process."""
        if line.startswith(model_export.DONE):
            report = json.loads(line[len(model_export.DONE) :])
            self.files = [Path(f) for f in report["files"]]
        elif line:
            self.log.appendPlainText(line)

    def _finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._read_output()
        if self._buffer:
            self.handle_line(clean_line(self._buffer))
            self._buffer = ""
        translate = self._translator.translate
        onnx = [f for f in self.files if f.suffix == ".onnx"]
        if onnx:
            self.status.setText(
                translate(
                    "l5.export.done",
                    files="\n".join(str(f) for f in self.files),
                    model=onnx[0].name,
                )
            )
            self.exported.emit(self.files)
        else:
            self.status.setText(translate("l5.export.failed", code=code))
        self._update_enabled()

    def retranslate(self) -> None:
        """Apply the current language."""
        translate = self._translator.translate
        self.runs_label.setText(translate("l5.export.runs"))
        self.int8.setText(translate("l5.export.int8"))
        self.export_button.setText(translate("l5.export.button"))
        self.destination.setText(translate("l5.export.destination", path=self.out_dir))
        self.refresh()


class L5Workbench(QWidget):
    """The dataset bar with the *Annotate* and *Train* tabs."""

    def __init__(
        self,
        translator: Translator,
        workspace: Path,
        models_dir: Path | None = None,
        parent: QWidget | None = None,
        l4_images: Path | None = None,
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self.workspace = workspace
        self.bar = DatasetBar(translator, workspace / datasets.DATASETS_DIR, l4_images)
        self.annotate = AnnotateTab(translator, self.bar)
        self.train = TrainTab(
            translator,
            self.bar,
            workspace / "runs",
            models_dir or yolo_models.default_models_dir(),
        )
        self.export = ExportTab(
            translator, workspace / "runs", workspace.parent / "L6" / "modele"
        )
        self.annotate.annotations_changed.connect(self.train.refresh)
        self.train.training_finished.connect(self.export.refresh)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.annotate, "")
        self.tabs.addTab(self.train, "")
        self.tabs.addTab(self.export, "")
        self.tabs.currentChanged.connect(lambda _: self.train.refresh())
        self.tabs.currentChanged.connect(lambda _: self.export.refresh())
        layout = QVBoxLayout(self)
        layout.addWidget(self.bar)
        layout.addWidget(self.tabs, stretch=1)
        translator.language_changed.connect(self.retranslate)
        self.retranslate()

    def showEvent(self, event: QShowEvent | None) -> None:
        """Pick up datasets saved meanwhile from L4."""
        self.bar.refresh()
        super().showEvent(event)

    def retranslate(self) -> None:
        """Apply the current language."""
        tr = self._translator.translate
        self.tabs.setTabText(0, tr("l5.tab.annotate"))
        self.tabs.setTabText(1, tr("l5.tab.train"))
        self.tabs.setTabText(2, tr("l5.tab.export"))
        self.bar.retranslate()
        self.annotate.retranslate()
        self.train.retranslate()
        self.export.retranslate()
