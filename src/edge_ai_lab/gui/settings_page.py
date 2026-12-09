"""Settings page: language, colour theme, Python environment, About, account."""

from collections.abc import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from edge_ai_lab import __version__
from edge_ai_lab.gui.account_panel import AccountPanel
from edge_ai_lab.gui.pages import heading_label
from edge_ai_lab.gui.theme import Theme, ThemeManager
from edge_ai_lab.gui.venv_panel import VenvPanel
from edge_ai_lab.i18n import Translator, available_languages


def _select_data(combo: QComboBox, value: str) -> None:
    """Select the combo entry whose item data equals ``value``."""
    index = combo.findData(value)
    if index >= 0 and index != combo.currentIndex():
        combo.setCurrentIndex(index)


def _connect_choice(combo: QComboBox, on_select: Callable[[str], None]) -> None:
    """Call ``on_select`` with the item data whenever the user picks an entry."""
    combo.currentIndexChanged.connect(lambda index: on_select(combo.itemData(index)))


class SettingsPage(QWidget):
    """Single page grouping all preferences in tabs."""

    def __init__(
        self,
        translator: Translator,
        theme_manager: ThemeManager,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator

        self.title_label = heading_label()
        self.tabs = QTabWidget()

        # General: language and theme.
        self.language_combo = QComboBox()
        for code, name in available_languages().items():
            self.language_combo.addItem(name, code)
        _select_data(self.language_combo, translator.language)
        _connect_choice(self.language_combo, translator.set_language)
        translator.language_changed.connect(
            lambda code: _select_data(self.language_combo, code)
        )

        self.theme_combo = QComboBox()
        for theme in Theme:
            self.theme_combo.addItem("", theme.value)
        _select_data(self.theme_combo, theme_manager.theme.value)
        _connect_choice(self.theme_combo, theme_manager.set_theme)
        theme_manager.theme_changed.connect(
            lambda value: _select_data(self.theme_combo, value)
        )

        self.language_label = QLabel()
        self.theme_label = QLabel()
        general = QWidget()
        form = QFormLayout(general)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.addRow(self.language_label, self.language_combo)
        form.addRow(self.theme_label, self.theme_combo)

        # Venv: Python environment details.
        self.venv_panel = VenvPanel(translator)

        # About: version and license.
        self.about_label = QLabel()
        self.about_label.setWordWrap(True)
        self.about_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        about = QWidget()
        QVBoxLayout(about).addWidget(self.about_label)

        # Account: the signed-in student.
        self.account_panel = AccountPanel(translator)

        self.tabs.addTab(general, "")
        self.tabs.addTab(self.venv_panel, "")
        self.tabs.addTab(about, "")
        self.tabs.addTab(self.account_panel, "")
        self._tab_keys = (
            "settings.tab.general",
            "settings.tab.venv",
            "settings.tab.about",
            "settings.tab.account",
        )

        layout = QVBoxLayout(self)
        layout.addWidget(self.title_label)
        layout.addWidget(self.tabs, stretch=1)

        translator.language_changed.connect(self.retranslate)
        self.retranslate()

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        translate = self._translator.translate
        self.title_label.setText(translate("settings.title"))
        for index, key in enumerate(self._tab_keys):
            self.tabs.setTabText(index, translate(key))
        self.language_label.setText(translate("settings.language"))
        self.theme_label.setText(translate("settings.theme"))
        for index in range(self.theme_combo.count()):
            theme = Theme(self.theme_combo.itemData(index))
            self.theme_combo.setItemText(index, translate(theme.label_key))
        self.about_label.setText(translate("about.text", version=__version__))
