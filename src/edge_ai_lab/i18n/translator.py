"""Runtime translator backed by JSON catalogs in ``locales/``.

Each catalog is a flat ``{"key": "text"}`` mapping named ``<code>.json``.
The special ``"_language_name"`` key holds the language's own name, shown
in the language selector. Adding a language only requires a new JSON file.

Lookup falls back to the default language, then to the key itself, so a
missing translation never crashes the GUI.
"""

import json
from functools import cache
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

LOCALES_DIR = Path(__file__).parent / "locales"
DEFAULT_LANGUAGE = "ro"
LANGUAGE_NAME_KEY = "_language_name"


@cache
def _load_catalog(code: str) -> dict[str, str]:
    """Load and cache the catalog for a language code.

    Raises:
        ValueError: If the file is not a flat mapping of strings to strings.
    """
    path = LOCALES_DIR / f"{code}.json"
    with path.open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    if not isinstance(catalog, dict) or not all(
        isinstance(key, str) and isinstance(text, str) for key, text in catalog.items()
    ):
        raise ValueError(f"Catalog {path.name} must map strings to strings")
    return catalog


def available_languages() -> dict[str, str]:
    """Return ``{code: native language name}`` for every installed catalog."""
    return {
        path.stem: _load_catalog(path.stem).get(LANGUAGE_NAME_KEY, path.stem)
        for path in sorted(LOCALES_DIR.glob("*.json"))
    }


class Translator(QObject):
    """Translate message keys and notify widgets when the language changes.

    Widgets connect to :attr:`language_changed` and re-apply their texts in
    a ``retranslate()`` method.
    """

    # PyQt6 6.12 stubs wrongly require "arguments"; fine at runtime.
    language_changed = pyqtSignal(str)  # type: ignore[call-arg]

    def __init__(self, language: str = DEFAULT_LANGUAGE, parent: QObject | None = None):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._language = (
            language if language in available_languages() else DEFAULT_LANGUAGE
        )

    @property
    def language(self) -> str:
        """Return the active language code."""
        return self._language

    def set_language(self, code: str) -> None:
        """Switch the active language and emit :attr:`language_changed`.

        Raises:
            ValueError: If no catalog exists for ``code``.
        """
        if code not in available_languages():
            raise ValueError(f"Unsupported language: {code!r}")
        if code != self._language:
            self._language = code
            self.language_changed.emit(code)

    def translate(self, key: str, **kwargs: object) -> str:
        """Return the translation of ``key``, formatted with ``kwargs``."""
        text = _load_catalog(self._language).get(key)
        if text is None:
            text = _load_catalog(DEFAULT_LANGUAGE).get(key, key)
        return text.format(**kwargs) if kwargs else text
