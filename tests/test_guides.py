import re

import pytest
from PyQt6.QtCore import Qt, QUrl

from edge_ai_lab import guides
from edge_ai_lab.gui.markdown_view import MarkdownView, heading_anchor
from edge_ai_lab.gui.pages import LabPage
from edge_ai_lab.i18n import Translator, available_languages
from edge_ai_lab.labs import LABS, LabInfo

GUIDE_FILES = sorted(guides.GUIDES_DIR.glob("*/*.md"))
LAB_IDS = {lab.lab_id for lab in LABS}


def test_l1_guide_exists():
    assert guides.GUIDES_DIR / "ro" / "L1.md" in GUIDE_FILES


@pytest.mark.parametrize("path", GUIDE_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_guide_location_matches_lab_and_language(path):
    assert path.stem in LAB_IDS
    assert path.parent.name in available_languages()


def test_missing_language_falls_back_to_romanian(tmp_path, monkeypatch):
    (tmp_path / "ro").mkdir()
    (tmp_path / "ro" / "L1.md").write_text("# L1 – ghid", encoding="utf-8")
    monkeypatch.setattr(guides, "GUIDES_DIR", tmp_path)
    assert guides.guide_path("L1", "en") == tmp_path / "ro" / "L1.md"
    assert guides.load_guide("L1", "en") == "# L1 – ghid"


@pytest.mark.parametrize("language", ["ro", "en"])
def test_every_lab_has_a_guide_in_every_language(language):
    for lab in LABS:
        path = guides.guide_path(lab.lab_id, language)
        assert path == guides.GUIDES_DIR / language / f"{lab.lab_id}.md"


@pytest.mark.parametrize("lab_id", [lab.lab_id for lab in LABS])
def test_translations_have_the_same_checklist(lab_id):
    ro = guides.expected_results(lab_id, "ro")
    en = guides.expected_results(lab_id, "en")
    assert [r.number for r in en] == [r.number for r in ro]
    assert len(ro) > 0


def test_every_lab_has_a_guide():
    assert all(guides.guide_path(lab.lab_id, "ro") for lab in LABS)


def test_lab_without_guide():
    assert guides.guide_path("L9", "ro") is None
    assert guides.load_guide("L9", "en") is None


def test_heading_anchor_matches_github():
    assert heading_anchor("5. Dispozitive USB: convertor USB–UART și cameră") == (
        "5-dispozitive-usb-convertor-usbuart-și-cameră"
    )


@pytest.mark.parametrize("path", GUIDE_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_internal_link_reaches_a_heading(qapp, path):
    text = path.read_text(encoding="utf-8")
    view = MarkdownView()
    view.resize(800, 400)
    view.set_markdown(text)
    anchors = re.findall(r"\]\(#([^)]+)\)", text)
    assert anchors
    broken = [a for a in anchors if not view.scroll_to_heading(a)]
    assert not broken, f"Links without heading: {broken}"


def test_clicking_toc_link_scrolls(qapp):
    view = MarkdownView()
    view.resize(800, 400)
    view.set_markdown(guides.load_guide("L1", "ro"))
    view.show()
    qapp.processEvents()
    assert view.verticalScrollBar().value() == 0

    view.follow_link(QUrl("#8-lista-de-verificare-finală"))
    assert view.verticalScrollBar().value() > 0
    view.close()


def test_l1_page_shows_guide_in_every_language(qapp):
    translator = Translator("ro")
    page = LabPage(LABS[0], translator)
    assert page.status_label is None
    assert "Obiective și materiale necesare" in page.guide_view.toPlainText()

    translator.set_language("en")  # the English guide replaces the Romanian one
    assert "Objectives and materials" in page.guide_view.toPlainText()
    assert page.title_label.text() == "L1 – Raspberry Pi 5 setup"


def test_lab_without_guide_shows_placeholder(qapp):
    page = LabPage(LabInfo("L9"), Translator("en"))  # no guide for this id
    assert page.guide_view is None
    assert page.status_label.text() == "Module under development."


def test_code_blocks_are_shaded(qapp):
    view = MarkdownView()
    view.set_markdown("Text\n\n```bash\nls -l\n```\n")
    shaded = {}
    block = view.document().begin()
    while block.isValid():
        brush = block.blockFormat().background()
        shaded[block.text()] = brush.style() != Qt.BrushStyle.NoBrush
        block = block.next()
    assert shaded == {"Text": False, "ls -l": True}


def test_guide_exports_as_markdown_and_pdf(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    translator = Translator("en")
    page = LabPage(LABS[0], translator)
    assert page.export_pdf_button.text() == "Export PDF…"
    assert page.guide_file_name("pdf") == "L1_en.pdf"

    markdown = page.export_guide("md", tmp_path / "L1.md")
    assert markdown.read_text(encoding="utf-8") == guides.load_guide("L1", "en")

    pdf = page.export_guide("pdf", tmp_path / "L1.pdf")
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF")
    assert data.count(b"/Type /Page\n") + data.count(b"/Type /Page ") > 3

    # through the buttons, in the language shown
    translator.set_language("ro")
    assert page.export_md_button.text() == "Exportă MD…"
    target = tmp_path / "ales.md"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), ""))
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    page.export_md_button.click()
    assert target.read_text(encoding="utf-8") == guides.load_guide("L1", "ro")
    assert str(target) in shown[0]


def test_export_buttons_show_only_on_the_guide_tab(qapp):
    page = LabPage(LABS[0], Translator("en"))
    page.show()
    corner = page.tabs.cornerWidget()
    assert corner.isVisible()
    page.tabs.setCurrentIndex(page.tabs.count() - 1)
    assert not corner.isVisible()
    page.hide()
    assert LabPage(LabInfo("L9"), Translator("en")).tabs.cornerWidget() is None
