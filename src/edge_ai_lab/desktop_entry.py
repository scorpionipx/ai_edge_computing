"""Desktop launcher (``.desktop`` file) for Linux: menu entry and app ID.

On Raspberry Pi OS, Qt registers the application with the desktop portal
under the ID :data:`APP_ID`; the portal looks for ``APP_ID.desktop`` and,
without it, Qt warns "Could not register app ID" when the app closes. The
file also adds Edge AI Lab to the applications menu. Install it once per
user, from the virtual environment the app runs in::

    python -m edge_ai_lab.desktop_entry install
    python -m edge_ai_lab.desktop_entry remove
"""

import argparse
import os
import sys
from pathlib import Path

from edge_ai_lab import __version__

APP_ID = "edge-ai-lab"
ICON = Path(__file__).parent / "resources" / "icon.svg"


def applications_dir() -> Path:
    """Return the user's folder for launchers (XDG data home)."""
    data_home = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(data_home) / "applications"


def entry_text(python: str = sys.executable) -> str:
    """Return the launcher, which starts the app with the given interpreter."""
    return "\n".join(
        [
            "[Desktop Entry]",
            "Type=Application",
            "Name=Edge AI Lab",
            "Comment=Edge AI lab platform (guides L1–L7 and tools)",
            "Comment[ro]=Platforma laboratorului Edge AI (ghiduri L1–L7 și unelte)",
            f'Exec="{python}" -m edge_ai_lab',
            f"Icon={ICON}",
            "Terminal=false",
            "Categories=Education;Science;",
            f"X-EdgeAILab-Version={__version__}",
            "",
        ]
    )


def install(folder: Path | None = None) -> Path:
    """Write ``APP_ID.desktop`` into ``folder`` (default: the user's menu)."""
    folder = folder or applications_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{APP_ID}.desktop"
    path.write_text(entry_text(), encoding="utf-8")
    return path


def remove(folder: Path | None = None) -> bool:
    """Delete the launcher; return whether there was one."""
    path = (folder or applications_dir()) / f"{APP_ID}.desktop"
    if not path.exists():
        return False
    path.unlink()
    return True


def main(argv: list[str] | None = None) -> int:
    """Command line: ``install`` or ``remove`` the launcher."""
    parser = argparse.ArgumentParser(prog="python -m edge_ai_lab.desktop_entry")
    parser.add_argument("action", choices=("install", "remove"))
    args = parser.parse_args(argv)
    if not sys.platform.startswith("linux"):
        print("Launchers (.desktop files) are only used on Linux.")
        return 1
    if args.action == "install":
        print(f"Installed {install()}")
    elif remove():
        print("Launcher removed.")
    else:
        print("There was no launcher to remove.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
