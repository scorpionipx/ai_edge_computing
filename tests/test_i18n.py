import json

import pytest

from edge_ai_lab.i18n import DEFAULT_LANGUAGE, Translator, available_languages
from edge_ai_lab.i18n.translator import LOCALES_DIR


def _catalog(code):
    return json.loads((LOCALES_DIR / f"{code}.json").read_text(encoding="utf-8"))


def test_romanian_and_english_available():
    languages = available_languages()
    assert languages["ro"] == "Română"
    assert languages["en"] == "English"


def test_all_catalogs_have_same_keys():
    reference = set(_catalog(DEFAULT_LANGUAGE))
    for code in available_languages():
        assert set(_catalog(code)) == reference, code


def test_translate_and_switch(qapp):
    translator = Translator("ro")
    assert translator.translate("nav.home") == "Acasă"

    emitted = []
    translator.language_changed.connect(emitted.append)
    translator.set_language("en")
    assert translator.translate("nav.home") == "Home"
    assert emitted == ["en"]


def test_format_arguments(qapp):
    assert "1.2.3" in Translator("en").translate("about.text", version="1.2.3")


def test_unknown_key_falls_back_to_key(qapp):
    assert Translator("en").translate("does.not.exist") == "does.not.exist"


def test_unknown_language(qapp):
    assert Translator("xx").language == DEFAULT_LANGUAGE
    with pytest.raises(ValueError):
        Translator().set_language("xx")
