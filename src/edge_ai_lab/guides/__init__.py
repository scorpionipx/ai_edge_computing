"""Laboratory guides (Markdown) shipped with the platform.

Guides live in ``guides/<language>/<lab id>.md``, e.g. ``guides/ro/L1.md``.
Romanian is the reference language: when a guide is missing in the active
language, the Romanian one is used.
"""

import re
from dataclasses import dataclass
from pathlib import Path

GUIDES_DIR = Path(__file__).parent
FALLBACK_LANGUAGE = "ro"


def guide_path(lab_id: str, language: str) -> Path | None:
    """Return the guide file for ``lab_id``, or ``None`` if there is none."""
    for code in dict.fromkeys((language, FALLBACK_LANGUAGE)):
        path = GUIDES_DIR / code / f"{lab_id}.md"
        if path.is_file():
            return path
    return None


def load_guide(lab_id: str, language: str) -> str | None:
    """Return the Markdown text of the guide for ``lab_id``, if any."""
    path = guide_path(lab_id, language)
    return path.read_text(encoding="utf-8") if path is not None else None


@dataclass(frozen=True)
class ExpectedResult:
    """One row of a guide's checklist of expected results."""

    number: int
    check: str
    expected: str


_CHECK_ROW = re.compile(r"^\|\s*(\d+)\s*\|(.*)\|\s*☐\s*\|\s*$")


def expected_results(lab_id: str, language: str) -> list[ExpectedResult]:
    """Return the checklist rows (``| n | ... | ☐ |``) of a lab's guide."""
    text = load_guide(lab_id, language) or ""
    results = []
    for line in text.splitlines():
        match = _CHECK_ROW.match(line)
        if match:
            cells = [cell.strip().replace("`", "") for cell in match[2].split("|")]
            results.append(ExpectedResult(int(match[1]), cells[0], cells[-1]))
    return results
