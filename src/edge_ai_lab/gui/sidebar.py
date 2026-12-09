"""Navigation sidebar made of exclusive, button-like entries.

Entries are added to the top group (pages) or pinned to the bottom group
(e.g. Settings). Exactly one entry is checked at a time; clicking one emits
:attr:`Sidebar.page_selected` with its page id.
"""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

SIDEBAR_WIDTH = 280
BUTTON_OBJECT_NAME = "sidebarButton"

_STYLE_TEMPLATE = """
#sidebar {{
    background: {panel};
    border: 1px solid {border};
    border-radius: 8px;
}}
QPushButton#{name} {{
    text-align: left;
    padding: 8px 12px;
    border: 1px solid {border};
    border-radius: 6px;
    background: {button};
    color: {text};
}}
QPushButton#{name}:hover {{
    background: {hover};
}}
QPushButton#{name}:pressed {{
    background: {pressed};
}}
QPushButton#{name}:checked {{
    background: {accent};
    border-color: {accent};
    color: {accent_text};
    font-weight: bold;
}}
"""


def build_style_sheet(palette: QPalette) -> str:
    """Return the sidebar style sheet using concrete colours from ``palette``.

    Concrete colours are used instead of ``palette(...)`` references because
    Qt resolves those only once, so they would not follow a theme change.
    """
    role = QPalette.ColorRole
    panel = palette.color(role.Base)
    button = palette.color(role.AlternateBase)
    is_dark = panel.lightness() < 128

    def shade(color: QColor, factor: int) -> str:
        """Lighten on dark themes, darken on light themes."""
        return (color.lighter(factor) if is_dark else color.darker(factor)).name()

    return _STYLE_TEMPLATE.format(
        name=BUTTON_OBJECT_NAME,
        panel=panel.name(),
        border=shade(button, 125 if not is_dark else 150),
        button=button.name(),
        hover=shade(button, 110 if not is_dark else 130),
        pressed=shade(button, 120 if not is_dark else 160),
        text=palette.color(role.Text).name(),
        accent=palette.color(role.Highlight).name(),
        accent_text=palette.color(role.HighlightedText).name(),
    )


class Sidebar(QFrame):
    """Vertical list of checkable navigation buttons."""

    # PyQt6 6.12 stubs wrongly require "arguments"; fine at runtime.
    page_selected = pyqtSignal(str)  # type: ignore[call-arg]

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.setFixedWidth(SIDEBAR_WIDTH)

        self._buttons: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        self._top = QVBoxLayout()
        self._top.setSpacing(4)
        self._bottom = QVBoxLayout()
        self._bottom.setSpacing(4)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addLayout(self._top)
        layout.addStretch(1)
        layout.addLayout(self._bottom)

        self.refresh_style()

    def refresh_style(self) -> None:
        """Rebuild the style sheet from the application's current palette.

        Call after the colour theme changes (see ``ThemeManager.theme_changed``).
        """
        self.setStyleSheet(build_style_sheet(QApplication.palette()))

    def add_entry(self, page_id: str, *, pinned_bottom: bool = False) -> QPushButton:
        """Add a navigation button for ``page_id`` and return it.

        Args:
            page_id: Identifier emitted by :attr:`page_selected`.
            pinned_bottom: Place the button in the group pinned to the bottom.
        """
        button = QPushButton()
        button.setObjectName(BUTTON_OBJECT_NAME)
        button.setCheckable(True)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        button.clicked.connect(lambda: self.page_selected.emit(page_id))
        self._group.addButton(button)
        self._buttons[page_id] = button
        (self._bottom if pinned_bottom else self._top).addWidget(button)
        return button

    def button(self, page_id: str) -> QPushButton:
        """Return the button of ``page_id``."""
        return self._buttons[page_id]

    @property
    def page_ids(self) -> list[str]:
        """Return all page ids, in insertion order."""
        return list(self._buttons)

    @property
    def current_page_id(self) -> str | None:
        """Return the page id of the checked button, if any."""
        checked = self._group.checkedButton()
        for page_id, button in self._buttons.items():
            if button is checked:
                return page_id
        return None

    def set_current(self, page_id: str) -> None:
        """Check the button of ``page_id`` without emitting a signal."""
        self._buttons[page_id].setChecked(True)
