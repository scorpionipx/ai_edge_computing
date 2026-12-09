"""Application icon and its registration with the desktop environment."""

import sys

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from edge_ai_lab.resources import ICON_PATH

# Matches the ``.desktop`` file name on Linux (``edge-ai-lab.desktop``), which
# Wayland compositors such as the one in Raspberry Pi OS use to find the icon.
DESKTOP_FILE_NAME = "edge-ai-lab"
# Windows groups taskbar buttons by this id; without it the Python icon shows.
WINDOWS_APP_ID = "ETTI.EdgeAILab"


def app_icon() -> QIcon:
    """Return the application icon (vector, sharp at every size)."""
    return QIcon(str(ICON_PATH))


def install_app_icon(app: QApplication) -> None:
    """Set the icon for every window, the taskbar and the desktop session."""
    app.setWindowIcon(app_icon())
    app.setDesktopFileName(DESKTOP_FILE_NAME)
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID)
