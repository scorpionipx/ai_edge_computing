"""Per-lab progress of the signed-in student: status, checklist and notes.

The checklist is the guide's table of expected results; checking an item
moves the lab to "in progress", checking all of them marks it "done".
Everything is saved in the student's database as soon as it changes (notes
shortly after typing stops), so work resumes after signing in again.
"""

from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from edge_ai_lab import guides
from edge_ai_lab.i18n import Translator
from edge_ai_lab.students import LabStatus, Student

NOTES_DELAY_MS = 500
NUMBER_ROLE = Qt.ItemDataRole.UserRole


def open_folder(path: Path) -> None:
    """Show a folder in the system file manager."""
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class ProgressPanel(QWidget):
    """The "Progress" tab of a lab page."""

    # lab id, LabStatus
    status_changed = pyqtSignal(str, object)  # type: ignore[call-arg]

    def __init__(
        self, lab_id: str, translator: Translator, parent: QWidget | None = None
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self.lab_id = lab_id
        self._translator = translator
        self.student: Student | None = None
        self._loading = False

        self.signed_out = QLabel()
        self.signed_out.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.signed_out.setWordWrap(True)

        self.status_label = QLabel()
        self.status = QComboBox()
        for status in LabStatus:
            self.status.addItem("", status.value)
        self.folder_label = QLabel()
        self.folder_label.setWordWrap(True)
        self.folder_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.open_button = QPushButton()
        self.copy_button = QPushButton()
        self.checks_label = QLabel()
        self.checks = QListWidget()
        self.notes_label = QLabel()
        self.notes = QPlainTextEdit()
        self._notes_timer = QTimer(self)
        self._notes_timer.setSingleShot(True)
        self._notes_timer.setInterval(NOTES_DELAY_MS)

        header = QHBoxLayout()
        header.addWidget(self.status_label)
        header.addWidget(self.status)
        header.addStretch(1)
        folder = QHBoxLayout()
        folder.addWidget(self.folder_label, stretch=1)
        folder.addWidget(self.copy_button)
        folder.addWidget(self.open_button)
        signed_in = QWidget()
        layout = QVBoxLayout(signed_in)
        layout.addLayout(header)
        layout.addLayout(folder)
        layout.addWidget(self.checks_label)
        layout.addWidget(self.checks, stretch=2)
        layout.addWidget(self.notes_label)
        layout.addWidget(self.notes, stretch=1)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.signed_out)
        self.stack.addWidget(signed_in)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.stack)

        self.status.currentIndexChanged.connect(self._status_picked)
        self.checks.itemChanged.connect(self._check_toggled)
        self.notes.textChanged.connect(self._notes_timer.start)
        self._notes_timer.timeout.connect(self.save_notes)
        self.open_button.clicked.connect(self._open_folder)
        self.copy_button.clicked.connect(self._copy_command)
        translator.language_changed.connect(self.retranslate)
        self.retranslate()

    # --- student -----------------------------------------------------------------

    def set_student(self, student: Student | None) -> None:
        """Show the progress of ``student`` (``None``: nobody signed in)."""
        self.save_notes()
        self.student = student
        self.stack.setCurrentIndex(0 if student is None else 1)
        if student is None:
            return
        self._loading = True
        self.status.setCurrentIndex(
            self.status.findData(student.status(self.lab_id).value)
        )
        self.notes.setPlainText(student.notes(self.lab_id))
        self._loading = False
        self._fill_checks()
        self.retranslate()

    @property
    def lab_folder(self) -> Path | None:
        """Return the student's work folder for this lab."""
        return None if self.student is None else self.student.lab_folder(self.lab_id)

    def _fill_checks(self) -> None:
        """List the guide's expected results, checked as stored."""
        self._loading = True
        self.checks.clear()
        done = self.student.checked(self.lab_id) if self.student else set()
        for result in guides.expected_results(self.lab_id, self._translator.language):
            item = QListWidgetItem(
                f"{result.number}. {result.check} → {result.expected}"
            )
            item.setData(NUMBER_ROLE, result.number)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            checked = result.number in done
            item.setCheckState(
                Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
            )
            self.checks.addItem(item)
        self._loading = False

    # --- changes -----------------------------------------------------------------

    def set_status(self, status: LabStatus) -> None:
        """Select ``status`` (saved through the combo box)."""
        self.status.setCurrentIndex(self.status.findData(status.value))

    def _status_picked(self, index: int) -> None:
        if self._loading or self.student is None:
            return
        status = LabStatus(self.status.itemData(index))
        self.student.set_status(self.lab_id, status)
        self.status_changed.emit(self.lab_id, status)

    def _check_toggled(self, item: QListWidgetItem) -> None:
        if self._loading or self.student is None:
            return
        checked = item.checkState() == Qt.CheckState.Checked
        self.student.set_checked(self.lab_id, int(item.data(NUMBER_ROLE)), checked)
        states = [
            self.checks.item(i).checkState() == Qt.CheckState.Checked  # type: ignore[union-attr]
            for i in range(self.checks.count())
        ]
        if all(states):
            self.set_status(LabStatus.DONE)
        elif any(states) and self.student.status(self.lab_id) != LabStatus.IN_PROGRESS:
            self.set_status(LabStatus.IN_PROGRESS)

    def save_notes(self) -> None:
        """Store the notes now (otherwise saved shortly after typing stops)."""
        self._notes_timer.stop()
        if self.student is not None and not self._loading:
            text = self.notes.toPlainText()
            if text != self.student.notes(self.lab_id):
                self.student.set_notes(self.lab_id, text)

    def _open_folder(self) -> None:
        if self.lab_folder is not None:
            open_folder(self.lab_folder)

    @property
    def export_command(self) -> str:
        """Return the shell command that points ``$LUCRU`` at the workspace."""
        if self.student is None:
            return ""
        return f'export LUCRU="{self.student.workspace.as_posix()}"'

    def _copy_command(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None and self.student is not None:
            clipboard.setText(self.export_command)

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        translate = self._translator.translate
        self.signed_out.setText(translate("progress.signed_out"))
        self.status_label.setText(translate("progress.status"))
        for index in range(self.status.count()):
            status = LabStatus(self.status.itemData(index))
            self.status.setItemText(index, translate(status.label_key))
        folder = self.lab_folder
        self.folder_label.setText(
            translate("progress.folder", path=folder) if folder else ""
        )
        self.open_button.setText(translate("progress.open_folder"))
        self.copy_button.setText(translate("progress.copy_export"))
        self.checks_label.setText(translate("progress.checks"))
        self.notes_label.setText(translate("progress.notes"))
        if self.student is not None:
            self._fill_checks()
