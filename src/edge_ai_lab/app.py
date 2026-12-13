"""Application entry point: creates the Qt application and the main window."""

import sys

from PyQt6.QtWidgets import QApplication

from edge_ai_lab import __version__
from edge_ai_lab.desktop_entry import APP_ID
from edge_ai_lab.gui.icon import install_app_icon
from edge_ai_lab.gui.main_window import MainWindow
from edge_ai_lab.gui.theme import ThemeManager
from edge_ai_lab.i18n import Translator
from edge_ai_lab.settings import AppSettings

ORGANIZATION_NAME = "ETTI"
APPLICATION_NAME = "EdgeAILab"


def main(argv: list[str] | None = None) -> int:
    """Start the GUI and block until the main window is closed.

    Args:
        argv: Command-line arguments passed to Qt (defaults to ``sys.argv``).

    Returns:
        The Qt event loop exit code.
    """
    app = QApplication(argv if argv is not None else sys.argv)
    app.setOrganizationName(ORGANIZATION_NAME)
    app.setApplicationName(APPLICATION_NAME)
    app.setApplicationVersion(__version__)
    # the same ID however the app is started (Linux: matches the launcher)
    app.setDesktopFileName(APP_ID)
    install_app_icon(app)

    settings = AppSettings()
    translator = Translator(settings.language)
    translator.language_changed.connect(settings.set_language)

    theme_manager = ThemeManager(app, settings.theme)
    theme_manager.theme_changed.connect(settings.set_theme)

    window = MainWindow(translator, theme_manager, require_login=True)
    window.show()
    return app.exec()
