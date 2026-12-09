from PyQt6.QtCore import QSettings

from edge_ai_lab.settings import AppSettings


def _settings(tmp_path):
    return AppSettings(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))


def test_defaults(tmp_path, qapp):
    settings = _settings(tmp_path)
    assert settings.language == "ro"
    assert settings.theme == "light"


def test_values_persist(tmp_path, qapp):
    _settings(tmp_path).set_theme("dark")
    _settings(tmp_path).set_language("en")
    reloaded = _settings(tmp_path)
    assert reloaded.theme == "dark"
    assert reloaded.language == "en"
