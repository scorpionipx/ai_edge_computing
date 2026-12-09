import xml.etree.ElementTree as ET

import pytest
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QColor

from edge_ai_lab.gui.icon import DESKTOP_FILE_NAME, app_icon, install_app_icon
from edge_ai_lab.resources import ICON_PATH


def test_icon_is_valid_svg():
    root = ET.parse(ICON_PATH).getroot()
    assert root.tag.endswith("svg")
    assert root.get("viewBox") == "0 0 256 256"


@pytest.mark.parametrize("size", [16, 32, 64, 256])
def test_icon_renders_at_every_size(qapp, size):
    icon = app_icon()
    assert not icon.isNull()
    image = icon.pixmap(QSize(size, size)).toImage()
    assert (image.width(), image.height()) == (size, size)
    # Centre is the white chip body; corners are transparent (rounded tile).
    assert image.pixelColor(size // 2, size // 3).lightness() > 200
    assert image.pixelColor(0, 0).alpha() == 0


def test_install_sets_window_icon_and_desktop_name(qapp):
    install_app_icon(qapp)
    assert not qapp.windowIcon().isNull()
    assert qapp.desktopFileName() == DESKTOP_FILE_NAME
    assert qapp.windowIcon().pixmap(QSize(32, 32)).toImage().pixelColor(
        16, 16
    ) != QColor(0, 0, 0, 0)
