from PyQt6.QtGui import QGuiApplication

from edge_ai_lab.environment import EnvironmentInfo
from edge_ai_lab.gui.venv_panel import VenvPanel
from edge_ai_lab.i18n import Translator

INFO = EnvironmentInfo(
    "3.11.2 (CPython)", "/venv/bin/python", None, "Debian", ("a==1", "b==2")
)


def _panel(translator, calls):
    def collect():
        calls.append(1)
        return INFO

    return VenvPanel(translator, collect=collect)


def test_environment_is_collected_lazily(qapp):
    calls = []
    panel = _panel(Translator("en"), calls)
    assert calls == []
    panel.show()
    qapp.processEvents()
    assert calls == [1]
    assert panel.packages_view.toPlainText() == "a==1\nb==2"
    assert panel.packages_label.text() == "Installed libraries (2):"
    panel.close()


def test_refresh_collects_again(qapp):
    calls = []
    panel = _panel(Translator("en"), calls)
    panel.refresh_button.click()
    panel.refresh_button.click()
    assert calls == [1, 1]


def test_no_venv_and_language_switch(qapp):
    translator = Translator("en")
    panel = _panel(translator, [])
    panel.refresh()
    assert "none (system Python)" in [label.text() for label in panel._value_labels]
    translator.set_language("ro")
    assert "niciunul (Python de sistem)" in [
        label.text() for label in panel._value_labels
    ]
    assert panel.copy_button.text() == "&Copiază"


def test_copy_to_clipboard(qapp):
    panel = _panel(Translator("en"), [])
    panel.copy_button.click()
    assert QGuiApplication.clipboard().text() == INFO.as_text()
