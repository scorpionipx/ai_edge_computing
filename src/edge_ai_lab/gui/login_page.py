"""Sign-in screen: open an existing student account or create a new one."""

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from edge_ai_lab.gui.pages import heading_label
from edge_ai_lab.i18n import Translator, available_languages
from edge_ai_lab.students import (
    GUEST_FOLDER,
    MIN_PASSWORD_LENGTH,
    Student,
    StudentError,
)


def password_field() -> QLineEdit:
    """Return a line edit that hides what is typed."""
    field = QLineEdit()
    field.setEchoMode(QLineEdit.EchoMode.Password)
    return field


class LoginPage(QWidget):
    """Shown before the labs; emits :attr:`signed_in` with the open account."""

    signed_in = pyqtSignal(object)  # type: ignore[call-arg]  # Student

    def __init__(
        self, translator: Translator, root: Path, parent: QWidget | None = None
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self.root = root

        self.title_label = heading_label()
        self.intro_label = QLabel()
        self.intro_label.setWordWrap(True)
        self.language = QComboBox()
        for code, name in available_languages().items():
            self.language.addItem(name, code)
        self.language.setCurrentIndex(self.language.findData(translator.language))
        self.language.currentIndexChanged.connect(
            lambda index: translator.set_language(self.language.itemData(index))
        )

        self.login_box = QGroupBox()
        self.login_user = QLineEdit()
        self.login_password = password_field()
        self.login_button = QPushButton()
        self.login_form = QFormLayout(self.login_box)
        self.login_form.addRow(QLabel(), self.login_user)
        self.login_form.addRow(QLabel(), self.login_password)
        self.login_form.addRow(self.login_button)

        self.create_box = QGroupBox()
        self.create_user = QLineEdit()
        self.create_name = QLineEdit()
        self.create_password = password_field()
        self.create_confirm = password_field()
        self.create_button = QPushButton()
        self.create_form = QFormLayout(self.create_box)
        for field in (
            self.create_user,
            self.create_name,
            self.create_password,
            self.create_confirm,
        ):
            self.create_form.addRow(QLabel(), field)
        self.create_form.addRow(self.create_button)

        self.guest_box = QGroupBox()
        self.guest_warning = QLabel()
        self.guest_warning.setWordWrap(True)
        self.guest_warning.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.guest_button = QPushButton()
        guest_layout = QHBoxLayout(self.guest_box)
        guest_layout.addWidget(self.guest_warning, stretch=1)
        guest_layout.addWidget(self.guest_button)

        self.error_label = QLabel()
        self.error_label.setStyleSheet("color: #d03030;")
        self.error_label.setWordWrap(True)
        self.folder_label = QLabel()
        self.folder_label.setStyleSheet("color: gray;")
        self.folder_label.setWordWrap(True)

        boxes = QHBoxLayout()
        boxes.addWidget(self.login_box)
        boxes.addWidget(self.create_box)
        column = QVBoxLayout()
        top = QHBoxLayout()
        top.addWidget(self.title_label, stretch=1)
        top.addWidget(self.language)
        column.addLayout(top)
        column.addWidget(self.intro_label)
        column.addLayout(boxes)
        column.addWidget(self.guest_box)
        column.addWidget(self.error_label)
        column.addWidget(self.folder_label)
        column.addStretch(1)
        center = QWidget()
        center.setMaximumWidth(860)
        center.setLayout(column)
        outer = QHBoxLayout(self)
        outer.addWidget(center, alignment=Qt.AlignmentFlag.AlignHCenter)

        self.login_button.clicked.connect(self.sign_in)
        self.login_password.returnPressed.connect(self.sign_in)
        self.create_button.clicked.connect(self.create_account)
        self.create_confirm.returnPressed.connect(self.create_account)
        self.guest_button.clicked.connect(lambda: self.continue_as_guest())
        translator.language_changed.connect(self._language_changed)
        self.retranslate()

    def _language_changed(self, code: str) -> None:
        self.language.setCurrentIndex(self.language.findData(code))
        self.retranslate()

    def _fail(self, error: StudentError) -> None:
        self.error_label.setText(
            self._translator.translate(error.key, minimum=MIN_PASSWORD_LENGTH)
        )

    def _done(self, student: Student) -> None:
        self.error_label.clear()
        for field in (
            self.login_password,
            self.create_password,
            self.create_confirm,
        ):
            field.clear()
        self.signed_in.emit(student)

    def sign_in(self) -> None:
        """Open the account typed in the sign-in box."""
        try:
            student = Student.login(
                self.root, self.login_user.text(), self.login_password.text()
            )
        except StudentError as error:
            self.login_password.clear()
            self._fail(error)
            return
        self._done(student)

    def create_account(self) -> None:
        """Create the account typed in the new-account box."""
        if self.create_password.text() != self.create_confirm.text():
            self._fail(StudentError("account.error.mismatch"))
            return
        try:
            student = Student.create(
                self.root,
                self.create_user.text(),
                self.create_password.text(),
                self.create_name.text(),
            )
        except StudentError as error:
            self._fail(error)
            return
        self.login_user.setText(student.username)
        self._done(student)

    @property
    def guest_folder(self) -> Path:
        """Return the folder of the guest account."""
        return self.root / GUEST_FOLDER

    def _confirm_guest(self) -> bool:
        translate = self._translator.translate
        answer = QMessageBox.warning(
            self,
            translate("account.guest_mode"),
            translate("account.guest_mode.confirm", path=self.guest_folder),
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def continue_as_guest(self, confirm: bool = True) -> None:
        """Open the shared guest account, after warning that it has no password."""
        if confirm and not self._confirm_guest():
            return
        self._done(Student.guest(self.root))

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        translate = self._translator.translate
        self.title_label.setText(translate("account.title"))
        self.intro_label.setText(translate("account.intro"))
        self.login_box.setTitle(translate("account.sign_in"))
        self.create_box.setTitle(translate("account.create"))
        labels = {
            self.login_form: ("account.username", "account.password"),
            self.create_form: (
                "account.username",
                "account.display_name",
                "account.password",
                "account.confirm",
            ),
        }
        for form, keys in labels.items():
            for row, key in enumerate(keys):
                label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                widget = label.widget() if label is not None else None
                if isinstance(widget, QLabel):
                    widget.setText(translate(key))
        self.create_user.setPlaceholderText(translate("account.username_hint"))
        self.create_password.setPlaceholderText(
            translate("account.password_hint", minimum=MIN_PASSWORD_LENGTH)
        )
        self.login_button.setText(translate("account.sign_in_button"))
        self.create_button.setText(translate("account.create_button"))
        self.folder_label.setText(translate("account.folder", path=self.root))
        self.guest_box.setTitle(translate("account.guest_mode"))
        self.guest_warning.setText(
            translate("account.guest_mode.warning", path=self.guest_folder)
        )
        self.guest_button.setText(translate("account.guest_mode.button"))
