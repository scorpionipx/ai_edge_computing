import pytest
from PyQt6.QtGui import QPalette

from edge_ai_lab.gui.theme import Theme, ThemeManager, build_palette


def _window_lightness(app):
    return app.palette().color(QPalette.ColorRole.Window).lightness()


def test_themes_are_independent_of_desktop_scheme(qapp, theme_manager):
    # Absolute thresholds: "light" must stay light on a dark-mode desktop.
    assert _window_lightness(qapp) > 200
    theme_manager.set_theme("dark")
    assert _window_lightness(qapp) < 60
    assert qapp.style().name().lower() == "fusion"


@pytest.mark.parametrize("theme", list(Theme))
def test_text_contrasts_with_background(theme):
    palette = build_palette(theme)
    text = palette.color(QPalette.ColorRole.WindowText).lightness()
    window = palette.color(QPalette.ColorRole.Window).lightness()
    assert abs(text - window) > 150


def test_theme_change_is_signalled_once(theme_manager):
    emitted = []
    theme_manager.theme_changed.connect(emitted.append)
    theme_manager.set_theme("dark")
    theme_manager.set_theme("dark")
    assert emitted == ["dark"]


def test_invalid_stored_theme_falls_back_to_default(qapp):
    assert ThemeManager(qapp, "purple").theme == Theme.LIGHT


def test_set_invalid_theme_raises(theme_manager):
    with pytest.raises(ValueError):
        theme_manager.set_theme("purple")
