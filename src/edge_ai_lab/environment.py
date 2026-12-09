"""Information about the Python runtime, installed libraries and OS.

Used by the *Venv* dialog and handy when students report problems: the
:meth:`EnvironmentInfo.as_text` report can be pasted into an issue.
"""

import contextlib
import platform
import sys
from dataclasses import dataclass
from importlib import metadata


@dataclass(frozen=True)
class EnvironmentInfo:
    """Snapshot of the execution environment."""

    python_version: str
    python_executable: str
    virtual_env: str | None
    os_name: str
    packages: tuple[str, ...]

    def as_text(self) -> str:
        """Return a plain-text report (packages formatted like ``pip freeze``)."""
        lines = [
            f"Python: {self.python_version}",
            f"Executable: {self.python_executable}",
            f"Virtual environment: {self.virtual_env or '-'}",
            f"OS: {self.os_name}",
            "",
            *self.packages,
        ]
        return "\n".join(lines)


def python_version() -> str:
    """Return e.g. ``"3.11.2 (CPython)"``."""
    return f"{platform.python_version()} ({platform.python_implementation()})"


def virtual_env() -> str | None:
    """Return the active virtual environment path, or ``None`` if there is none."""
    return sys.prefix if sys.prefix != sys.base_prefix else None


def os_name() -> str:
    """Return a human-readable OS name, e.g. ``"Debian GNU/Linux 12 · aarch64"``."""
    name = f"{platform.system()} {platform.release()}"
    if sys.platform.startswith("linux"):
        with contextlib.suppress(OSError, KeyError):
            name = platform.freedesktop_os_release()["PRETTY_NAME"]
    return f"{name} ({platform.version()}) · {platform.machine()}"


def installed_packages() -> tuple[str, ...]:
    """Return installed distributions as sorted ``name==version`` lines.

    Equivalent to ``pip freeze``, but read through :mod:`importlib.metadata`
    so it works without pip and without starting a subprocess.
    """
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            found.setdefault(name.lower(), f"{name}=={dist.version}")
    return tuple(found[key] for key in sorted(found))


def collect() -> EnvironmentInfo:
    """Gather the current environment information."""
    return EnvironmentInfo(
        python_version=python_version(),
        python_executable=sys.executable,
        virtual_env=virtual_env(),
        os_name=os_name(),
        packages=installed_packages(),
    )
