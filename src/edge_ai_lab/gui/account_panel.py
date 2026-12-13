"""Settings tab of the signed-in student: folders, password and signing out."""

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from edge_ai_lab.gui.login_page import password_field
from edge_ai_lab.gui.progress_panel import open_folder
from edge_ai_lab.i18n import Translator
from edge_ai_lab.students import MIN_PASSWORD_LENGTH, Student, StudentError


def display_name(translator: Translator, student: Student | None) -> str:
    """Return how the account is named in the interface ("Guest" for guests)."""
    if student is None:
        return ""
    if student.is_guest:
        return translator.translate("account.guest_mode.name")
    return student.username


def selectable_label() -> QLabel:
    """Return a label whose text can be selected and copied."""
    label = QLabel()
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setWordWrap(True)
    return label


class AccountPanel(QWidget):
    """Who is signed in, where their files are, password change, sign out."""

    sign_out_requested = pyqtSignal()  # type: ignore[call-arg]

    def __init__(self, translator: Translator, parent: QWidget | None = None):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self.student: Student | None = None

        self.user_value = selectable_label()
        self.folder_value = selectable_label()
        self.workspace_value = selectable_label()
        self.open_button = QPushButton()
        self.sign_out_button = QPushButton()
        self.info = QFormLayout()
        self.info.addRow(QLabel(), self.user_value)
        self.info.addRow(QLabel(), self.folder_value)
        self.info.addRow(QLabel(), self.workspace_value)
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.sign_out_button)
        buttons.addStretch(1)

        self.password_box = QGroupBox()
        self.old_password = password_field()
        self.new_password = password_field()
        self.confirm_password = password_field()
        self.change_button = QPushButton()
        self.message = QLabel()
        self.password_form = QFormLayout(self.password_box)
        self.password_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint
        )
        for field in (self.old_password, self.new_password, self.confirm_password):
            field.setMinimumWidth(240)
            self.password_form.addRow(QLabel(), field)
        self.password_form.addRow(self.change_button)
        self.password_form.addRow(self.message)

        self.guest_label = QLabel()
        self.guest_warning = QLabel()
        self.guest_warning.setWordWrap(True)
        self.guest_warning.setStyleSheet("color: #d03030;")
        layout = QVBoxLayout(self)
        layout.addWidget(self.guest_label)
        layout.addWidget(self.guest_warning)
        layout.addLayout(self.info)
        layout.addLayout(buttons)
        layout.addWidget(self.password_box)
        layout.addStretch(1)

        self.open_button.clicked.connect(self._open_workspace)
        self.sign_out_button.clicked.connect(self.sign_out_requested)
        self.change_button.clicked.connect(self.change_password)
        translator.language_changed.connect(self.retranslate)
        self.set_student(None)

    def set_student(self, student: Student | None) -> None:
        """Show the details of ``student`` (``None``: nobody signed in)."""
        self.student = student
        signed_in = student is not None
        self.guest_label.setVisible(not signed_in)
        for widget in (self.open_button, self.sign_out_button):
            widget.setVisible(signed_in)
        is_guest = student is not None and student.is_guest
        self.password_box.setVisible(signed_in and not is_guest)
        self.guest_warning.setVisible(is_guest)
        self.message.clear()
        self.retranslate()

    def _open_workspace(self) -> None:
        if self.student is not None:
            open_folder(self.student.workspace)

    def change_password(self) -> None:
        """Change the password using the three fields of the panel."""
        if self.student is None:
            return
        translate = self._translator.translate
        if self.new_password.text() != self.confirm_password.text():
            self.message.setText(translate("account.error.mismatch"))
            return
        try:
            self.student.change_password(
                self.old_password.text(), self.new_password.text()
            )
        except StudentError as error:
            self.message.setText(translate(error.key, minimum=MIN_PASSWORD_LENGTH))
        else:
            self.message.setText(translate("account.password_changed"))
        for field in (self.old_password, self.new_password, self.confirm_password):
            field.clear()

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        translate = self._translator.translate
        student = self.student
        self.guest_label.setText(translate("account.guest"))
        if student is not None and student.is_guest:
            self.guest_warning.setText(
                translate("account.guest_mode.warning", path=student.folder)
            )
        rows = (
            ("account.user", display_name(self._translator, student)),
            ("account.student_folder", student.folder if student else ""),
            ("account.workspace", student.workspace if student else ""),
        )
        for row, (key, value) in enumerate(rows):
            label = self.info.itemAt(row, QFormLayout.ItemRole.LabelRole)
            field = self.info.itemAt(row, QFormLayout.ItemRole.FieldRole)
            for item, text in ((label, translate(key)), (field, str(value))):
                widget = item.widget() if item is not None else None
                if isinstance(widget, QLabel):
                    widget.setText(text)
                    widget.setVisible(student is not None)
        if student is not None and student.display_name and not student.is_guest:
            self.user_value.setText(f"{student.username} ({student.display_name})")
        self.open_button.setText(translate("account.open_workspace"))
        self.sign_out_button.setText(translate("account.sign_out"))
        self.password_box.setTitle(translate("account.change_password"))
        keys = ("account.old_password", "account.new_password", "account.confirm")
        for row, key in enumerate(keys):
            item = self.password_form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            widget = item.widget() if item is not None else None
            if isinstance(widget, QLabel):
                widget.setText(translate(key))
        self.change_button.setText(translate("account.change_button"))
