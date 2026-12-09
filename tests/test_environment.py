import platform
import sys

from edge_ai_lab import environment


def test_collect_reports_running_interpreter():
    info = environment.collect()
    assert info.python_version.startswith(platform.python_version())
    assert info.python_executable == sys.executable
    assert info.os_name


def test_packages_look_like_pip_freeze():
    packages = environment.installed_packages()
    assert any(p.startswith("PyQt6==") for p in packages)
    assert all("==" in p for p in packages)
    names = [p.split("==")[0].lower() for p in packages]
    assert names == sorted(names)


def test_virtual_env_detection(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/venv")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    assert environment.virtual_env() == "/venv"
    monkeypatch.setattr(sys, "base_prefix", "/venv")
    assert environment.virtual_env() is None


def test_text_report_contains_everything():
    info = environment.EnvironmentInfo("3.11.2", "/py", None, "Linux", ("a==1",))
    text = info.as_text()
    for part in ("3.11.2", "/py", "Linux", "a==1"):
        assert part in text
