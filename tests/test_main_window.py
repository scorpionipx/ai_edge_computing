import pytest
from PyQt6.QtGui import QPalette
from PyQt6.QtWidgets import QApplication, QToolBar

from edge_ai_lab.gui.main_window import HOME_PAGE, SETTINGS_PAGE, MainWindow
from edge_ai_lab.gui.theme import Theme
from edge_ai_lab.i18n import Translator
from edge_ai_lab.labs import LABS


@pytest.fixture
def window(theme_manager):
    return MainWindow(Translator("ro"), theme_manager)


def test_single_window_without_menus_or_toolbars(window):
    assert window.menuBar().actions() == []
    # Tools may embed their own toolbars (plot zoom); the window has none.
    assert [
        bar for bar in window.findChildren(QToolBar) if bar.parent() is window
    ] == []


def test_sidebar_lists_home_labs_and_settings(window):
    expected = [HOME_PAGE, *(lab.lab_id for lab in LABS), SETTINGS_PAGE]
    assert window.page_ids == expected
    assert window.pages.count() == len(expected)
    assert window.current_page_id == HOME_PAGE


def test_navigate_by_id(window):
    window.navigate("L3")
    assert window.current_page_id == "L3"
    assert window.pages.currentIndex() == window.page_ids.index("L3")

    window.navigate(SETTINGS_PAGE)
    assert window.pages.currentWidget() is window.settings_page

    with pytest.raises(KeyError):
        window.navigate("nope")


def test_clicking_sidebar_changes_page(window):
    window.sidebar.button("L2").click()
    assert window.current_page_id == "L2"
    assert window.pages.currentIndex() == 2

    window.sidebar.button(SETTINGS_PAGE).click()
    assert window.pages.currentWidget() is window.settings_page
    assert not window.sidebar.button("L2").isChecked()


def test_language_setting_retranslates_whole_window(window):
    settings = window.settings_page
    assert window.sidebar.button(HOME_PAGE).text() == "Acasă"

    settings.language_combo.setCurrentIndex(settings.language_combo.findData("en"))

    assert window.sidebar.button(HOME_PAGE).text() == "Home"
    assert settings.tabs.tabText(0) == "General"
    assert settings.theme_combo.currentText() == "Light"
    assert window.windowTitle() == "AI and Edge Computing Educational Platform"


def test_theme_setting_applies_theme(window, theme_manager):
    combo = window.settings_page.theme_combo
    assert [combo.itemData(i) for i in range(combo.count())] == ["light", "dark"]
    assert combo.currentText() == "Luminoasă"

    combo.setCurrentIndex(combo.findData("dark"))
    assert theme_manager.theme == Theme.DARK

    theme_manager.set_theme("light")  # changed elsewhere: combo follows
    assert combo.currentData() == "light"


def test_venv_tab_shows_environment(window):
    settings = window.settings_page
    assert [settings.tabs.tabText(i) for i in range(3)] == ["General", "Venv", "Despre"]
    assert settings.tabs.widget(1) is settings.venv_panel
    assert "PyQt6==" in settings.venv_panel.info.as_text()


def test_settings_is_pinned_below_the_pages(window):
    window.resize(1024, 900)
    window.show()
    last_lab = window.sidebar.button(LABS[-1].lab_id)
    settings = window.sidebar.button(SETTINGS_PAGE)
    gap = settings.geometry().top() - last_lab.geometry().bottom()
    assert gap > 100  # separated by the stretch, at the bottom of the sidebar
    assert settings.geometry().bottom() > window.sidebar.height() - 30
    window.close()


def test_entries_are_exclusive_checkable_buttons(window):
    buttons = [window.sidebar.button(page_id) for page_id in window.page_ids]
    assert all(b.isCheckable() for b in buttons)
    assert [b.isChecked() for b in buttons].count(True) == 1


def test_sidebar_follows_theme_changes(window, theme_manager):
    def panel_color():
        return window.sidebar.styleSheet().split("background:")[1].split(";")[0].strip()

    light = panel_color()
    theme_manager.set_theme("dark")
    dark = panel_color()
    assert light != dark
    assert dark == QApplication.palette().color(QPalette.ColorRole.Base).name()
