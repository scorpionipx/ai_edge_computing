"""Persistent user preferences stored with :class:`QSettings`."""

from PyQt6.QtCore import QSettings

from edge_ai_lab.gui.theme import DEFAULT_THEME
from edge_ai_lab.i18n import DEFAULT_LANGUAGE


class AppSettings:
    """Thin typed wrapper over :class:`QSettings`.

    The storage location is platform specific (an INI file under
    ``~/.config`` on Raspberry Pi OS, the registry on Windows).
    """

    _LANGUAGE_KEY = "ui/language"
    _THEME_KEY = "ui/theme"

    def __init__(self, settings: QSettings | None = None):
        self._settings = settings if settings is not None else QSettings()

    @property
    def language(self) -> str:
        """Return the stored interface language code."""
        return str(self._settings.value(self._LANGUAGE_KEY, DEFAULT_LANGUAGE))

    def set_language(self, code: str) -> None:
        """Persist the interface language code."""
        self._settings.setValue(self._LANGUAGE_KEY, code)

    @property
    def theme(self) -> str:
        """Return the stored colour theme name."""
        return str(self._settings.value(self._THEME_KEY, DEFAULT_THEME.value))

    def set_theme(self, theme: str) -> None:
        """Persist the colour theme name."""
        self._settings.setValue(self._THEME_KEY, theme)
