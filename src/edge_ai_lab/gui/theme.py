"""Light and dark colour themes.

Themes use Qt's cross-platform *Fusion* style with an explicit palette, so
the platform looks the same on Raspberry Pi OS, over VNC and on Windows,
regardless of the desktop's own theme.
"""

from enum import StrEnum

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

STYLE_NAME = "Fusion"


class Theme(StrEnum):
    """Available colour themes; the value is stored in the settings."""

    LIGHT = "light"
    DARK = "dark"

    @property
    def label_key(self) -> str:
        """Return the i18n key of the theme's display name."""
        return f"theme.{self.value}"


DEFAULT_THEME = Theme.LIGHT

_ROLE = QPalette.ColorRole
_GROUP = QPalette.ColorGroup

# Colour role -> hex colour. Both palettes are explicit: Fusion's standard
# palette follows the desktop's colour scheme, so "light" would turn dark on
# a desktop that is set to dark mode.
_LIGHT_COLORS: dict[QPalette.ColorRole, str] = {
    _ROLE.Window: "#efefef",
    _ROLE.WindowText: "#1a1a1a",
    _ROLE.Base: "#ffffff",
    _ROLE.AlternateBase: "#f5f5f5",
    _ROLE.ToolTipBase: "#ffffdc",
    _ROLE.ToolTipText: "#1a1a1a",
    _ROLE.PlaceholderText: "#7f7f7f",
    _ROLE.Text: "#1a1a1a",
    _ROLE.Button: "#efefef",
    _ROLE.ButtonText: "#1a1a1a",
    _ROLE.BrightText: "#d40000",
    _ROLE.Light: "#ffffff",
    _ROLE.Midlight: "#e3e3e3",
    _ROLE.Mid: "#b8b8b8",
    _ROLE.Dark: "#9f9f9f",
    _ROLE.Shadow: "#767676",
    _ROLE.Highlight: "#3071d1",
    _ROLE.HighlightedText: "#ffffff",
    _ROLE.Link: "#0b5bd3",
    _ROLE.LinkVisited: "#7a3fc4",
}
_LIGHT_DISABLED_COLORS: dict[QPalette.ColorRole, str] = {
    _ROLE.WindowText: "#9a9a9a",
    _ROLE.Text: "#9a9a9a",
    _ROLE.ButtonText: "#9a9a9a",
    _ROLE.Highlight: "#c8c8c8",
    _ROLE.HighlightedText: "#7a7a7a",
}

_DARK_COLORS: dict[QPalette.ColorRole, str] = {
    _ROLE.Window: "#2b2b2b",
    _ROLE.WindowText: "#e6e6e6",
    _ROLE.Base: "#1f1f1f",
    _ROLE.AlternateBase: "#2f2f2f",
    _ROLE.ToolTipBase: "#3a3a3a",
    _ROLE.ToolTipText: "#e6e6e6",
    _ROLE.PlaceholderText: "#8c8c8c",
    _ROLE.Text: "#e6e6e6",
    _ROLE.Button: "#353535",
    _ROLE.ButtonText: "#e6e6e6",
    _ROLE.BrightText: "#ff5c5c",
    _ROLE.Light: "#474747",
    _ROLE.Midlight: "#3c3c3c",
    _ROLE.Mid: "#2a2a2a",
    _ROLE.Dark: "#1a1a1a",
    _ROLE.Shadow: "#000000",
    _ROLE.Highlight: "#3d7bd9",
    _ROLE.HighlightedText: "#ffffff",
    _ROLE.Link: "#6ea8ff",
    _ROLE.LinkVisited: "#b48cff",
}
_DARK_DISABLED_COLORS: dict[QPalette.ColorRole, str] = {
    _ROLE.WindowText: "#7a7a7a",
    _ROLE.Text: "#7a7a7a",
    _ROLE.ButtonText: "#7a7a7a",
    _ROLE.Highlight: "#4a4a4a",
    _ROLE.HighlightedText: "#9a9a9a",
}


_PALETTES = {
    Theme.LIGHT: (_LIGHT_COLORS, _LIGHT_DISABLED_COLORS),
    Theme.DARK: (_DARK_COLORS, _DARK_DISABLED_COLORS),
}


def build_palette(theme: Theme) -> QPalette:
    """Return the palette for ``theme``."""
    colors, disabled_colors = _PALETTES[theme]
    palette = QPalette()
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role, color in disabled_colors.items():
        palette.setColor(_GROUP.Disabled, role, QColor(color))
    return palette


class ThemeManager(QObject):
    """Apply a theme to the application and notify listeners of changes."""

    # PyQt6 6.12 stubs wrongly require "arguments"; fine at runtime.
    theme_changed = pyqtSignal(str)  # type: ignore[call-arg]

    def __init__(self, app: QApplication, theme: str = DEFAULT_THEME):
        super().__init__()
        self._app = app
        self._app.setStyle(STYLE_NAME)
        valid = {item.value for item in Theme}
        self._theme = Theme(theme) if theme in valid else DEFAULT_THEME
        self._apply()

    @property
    def theme(self) -> Theme:
        """Return the active theme."""
        return self._theme

    def set_theme(self, theme: str) -> None:
        """Switch to ``theme`` and emit :attr:`theme_changed`.

        Raises:
            ValueError: If ``theme`` is not a :class:`Theme` value.
        """
        new_theme = Theme(theme)
        if new_theme is not self._theme:
            self._theme = new_theme
            self._apply()
            self.theme_changed.emit(new_theme.value)

    def _apply(self) -> None:
        """Install the palette of the active theme."""
        self._app.setPalette(build_palette(self._theme))
