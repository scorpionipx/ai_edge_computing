import os

import pytest

# Run Qt without a display (CI, SSH sessions).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QStandardPaths
from PyQt6.QtWidgets import QApplication

from edge_ai_lab.gui.theme import Theme, ThemeManager

# Keep tests away from the user's real data folders.
QStandardPaths.setTestModeEnabled(True)


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def theme_manager(qapp):
    manager = ThemeManager(qapp, Theme.LIGHT)
    yield manager
    manager.set_theme(Theme.LIGHT)  # the palette is global: reset it
