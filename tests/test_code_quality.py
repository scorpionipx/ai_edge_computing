"""Code quality gates, run as part of the normal test suite.

Covers PEP 8 / PEP 257 (ruff lint), consistent formatting (ruff format),
PEP 484 typing (mypy --strict) and project conventions that no tool checks:
pinned dependencies, a single version number and complete translations.

Run only these with ``pytest -m quality``; skip them with ``-m "not quality"``.
"""

import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from mypy import api as mypy_api

import edge_ai_lab
from edge_ai_lab.gui.theme import Theme
from edge_ai_lab.i18n.translator import LANGUAGE_NAME_KEY, LOCALES_DIR
from edge_ai_lab.labs import LABS
from edge_ai_lab.students import LabStatus

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "edge_ai_lab"
# Dotted lowercase literals such as "nav.home" are treated as i18n keys.
_KEY_PATTERN = re.compile(r"[a-z][a-z0-9]*(\.[a-z0-9_]+)+")
# ...except file names such as "icon.svg".
_FILE_NAME = re.compile(
    r".+\.(svg|png|jpg|ico|json|md|py|txt|csv|yaml|toml|ini|desktop|sqlite|pt)"
)

pytestmark = pytest.mark.quality


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ruff_lint():
    result = _run("ruff", "check", "--no-fix", "--output-format=concise", ".")
    assert result.returncode == 0, result.stdout + result.stderr


def test_ruff_format():
    result = _run("ruff", "format", "--check", "--diff", ".")
    assert result.returncode == 0, "Run `ruff format .`\n" + result.stdout


def test_mypy_strict():
    stdout, stderr, status = mypy_api.run(
        ["--config-file", str(ROOT / "pyproject.toml")]
    )
    assert status == 0, stdout + stderr


@pytest.mark.parametrize("name", ["requirements.txt", "requirements-dev.txt"])
def test_requirements_are_pinned(name):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    specs = [
        ln.strip() for ln in lines if ln.strip() and not ln.startswith(("#", "-r"))
    ]
    assert specs, f"{name} is empty"
    unpinned = [spec for spec in specs if not re.fullmatch(r"[\w.\-]+==[\w.]+", spec)]
    assert not unpinned, f"Pin exact versions (pkg==x.y.z) in {name}: {unpinned}"


def test_single_version_number():
    with (ROOT / "pyproject.toml").open("rb") as handle:
        project_version = tomllib.load(handle)["project"]["version"]
    assert project_version == edge_ai_lab.__version__


def _translation_keys_used_in_source() -> set[str]:
    """Collect i18n keys: every dotted lowercase string literal in ``src``."""
    keys: set[str] = set()
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        keys.update(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _KEY_PATTERN.fullmatch(node.value)
            and not _FILE_NAME.fullmatch(node.value)
        )
    # Keys built dynamically at runtime.
    for lab in LABS:
        keys.update({lab.title_key, lab.description_key})
    keys.update(theme.label_key for theme in Theme)
    keys.update(status.label_key for status in LabStatus)
    return keys


@pytest.mark.parametrize(
    "path", sorted(LOCALES_DIR.glob("*.json")), ids=lambda p: p.stem
)
def test_catalog_matches_source(path):
    catalog = json.loads(path.read_text(encoding="utf-8"))
    used = _translation_keys_used_in_source()
    defined = set(catalog) - {LANGUAGE_NAME_KEY}

    assert not used - defined, f"Missing translations: {sorted(used - defined)}"
    assert not defined - used, f"Unused translations: {sorted(defined - used)}"
    assert all(text.strip() for text in catalog.values()), "Empty translation"
