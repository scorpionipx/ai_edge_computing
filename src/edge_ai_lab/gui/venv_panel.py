"""Panel showing the Python environment: version, libraries and OS."""

from collections.abc import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontDatabase, QGuiApplication, QShowEvent
from PyQt6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from edge_ai_lab import environment
from edge_ai_lab.environment import EnvironmentInfo
from edge_ai_lab.i18n import Translator


class VenvPanel(QWidget):
    """Read-only view of an :class:`EnvironmentInfo` with refresh and copy.

    The environment is collected lazily, the first time the panel is shown,
    so building the GUI stays fast.
    """

    def __init__(
        self,
        translator: Translator,
        collect: Callable[[], EnvironmentInfo] = environment.collect,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self._collect = collect
        self._info: EnvironmentInfo | None = None

        self._form = QFormLayout()
        self._row_keys = (
            "venv.python",
            "venv.executable",
            "venv.environment",
            "venv.os",
        )
        self._name_labels = [QLabel() for _ in self._row_keys]
        self._value_labels = [self._selectable_label() for _ in self._row_keys]
        for name, value in zip(self._name_labels, self._value_labels, strict=True):
            self._form.addRow(name, value)

        self.packages_label = QLabel()
        self.packages_view = QPlainTextEdit()
        self.packages_view.setReadOnly(True)
        self.packages_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.packages_view.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )

        self.refresh_button = QPushButton()
        self.refresh_button.clicked.connect(self.refresh)
        self.copy_button = QPushButton()
        self.copy_button.clicked.connect(self.copy_to_clipboard)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.refresh_button)
        buttons.addWidget(self.copy_button)

        layout = QVBoxLayout(self)
        layout.addLayout(self._form)
        layout.addWidget(self.packages_label)
        layout.addWidget(self.packages_view, stretch=1)
        layout.addLayout(buttons)

        translator.language_changed.connect(self.retranslate)
        self.retranslate()

    @staticmethod
    def _selectable_label() -> QLabel:
        """Return a label whose text can be selected and copied."""
        label = QLabel()
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    @property
    def info(self) -> EnvironmentInfo:
        """Return the environment shown, collecting it on first access."""
        return self._info if self._info is not None else self.refresh()

    def showEvent(self, event: QShowEvent | None) -> None:
        """Collect the environment the first time the panel becomes visible."""
        if self._info is None:
            self.refresh()
        super().showEvent(event)

    def refresh(self) -> EnvironmentInfo:
        """Collect the environment again, update the view and return it."""
        info = self._info = self._collect()
        self.packages_view.setPlainText("\n".join(info.packages))
        self.retranslate()
        return info

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        translate = self._translator.translate
        for label, key in zip(self._name_labels, self._row_keys, strict=True):
            label.setText(translate(key))
        self.refresh_button.setText(translate("venv.refresh"))
        self.copy_button.setText(translate("venv.copy"))

        info = self._info
        if info is None:
            self.packages_label.setText(translate("venv.packages", count="…"))
            return
        values = (
            info.python_version,
            info.python_executable,
            info.virtual_env or translate("venv.not_active"),
            info.os_name,
        )
        for label, value in zip(self._value_labels, values, strict=True):
            label.setText(value)
        self.packages_label.setText(
            translate("venv.packages", count=len(info.packages))
        )

    def copy_to_clipboard(self) -> None:
        """Copy the full environment report to the clipboard."""
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.info.as_text())
