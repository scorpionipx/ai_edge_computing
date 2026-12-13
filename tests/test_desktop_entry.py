"""Linux launcher (.desktop file) and the application ID."""

import sys

from edge_ai_lab import __version__, desktop_entry


def test_entry_starts_the_app_with_the_given_python():
    text = desktop_entry.entry_text("/home/rpi/app/.venv/bin/python3")
    lines = text.splitlines()
    assert lines[0] == "[Desktop Entry]"
    assert 'Exec="/home/rpi/app/.venv/bin/python3" -m edge_ai_lab' in lines
    assert f"X-EdgeAILab-Version={__version__}" in lines
    icon = next(line for line in lines if line.startswith("Icon="))
    assert desktop_entry.ICON.exists() and icon == f"Icon={desktop_entry.ICON}"


def test_install_and_remove(tmp_path):
    path = desktop_entry.install(tmp_path / "applications")
    assert path.name == "edge-ai-lab.desktop"
    assert f'"{sys.executable}" -m edge_ai_lab' in path.read_text(encoding="utf-8")
    assert desktop_entry.install(tmp_path / "applications") == path  # again: ok
    assert desktop_entry.remove(tmp_path / "applications")
    assert not path.exists()
    assert not desktop_entry.remove(tmp_path / "applications")


def test_default_folder_follows_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert desktop_entry.applications_dir() == tmp_path / "applications"


def test_command_line(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "linux")
    assert desktop_entry.main(["install"]) == 0
    assert (tmp_path / "applications" / "edge-ai-lab.desktop").exists()
    assert desktop_entry.main(["remove"]) == 0
    assert "removed" in capsys.readouterr().out
    monkeypatch.setattr(sys, "platform", "win32")
    assert desktop_entry.main(["install"]) == 1


def test_app_uses_the_launcher_id():
    import inspect

    from edge_ai_lab import app

    assert "setDesktopFileName(APP_ID)" in inspect.getsource(app.main)
    assert desktop_entry.APP_ID == "edge-ai-lab"
