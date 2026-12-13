"""Content pages shown in the main window's stacked area."""

from pathlib import Path

from PyQt6.QtCore import QStandardPaths, Qt
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from edge_ai_lab import guides
from edge_ai_lab.gui import guide_export
from edge_ai_lab.gui.lab_tools import LazyTab, tools_for
from edge_ai_lab.gui.markdown_view import MarkdownView
from edge_ai_lab.gui.progress_panel import ProgressPanel
from edge_ai_lab.gui.theme import ThemeManager
from edge_ai_lab.i18n import Translator
from edge_ai_lab.labs import LabInfo
from edge_ai_lab.students import Student

HEADING_SCALE = 1.6


def heading_label() -> QLabel:
    """Return an empty label styled as a page heading."""
    label = QLabel()
    font = label.font()
    font.setPointSizeF(font.pointSizeF() * HEADING_SCALE)
    font.setBold(True)
    label.setFont(font)
    return label


class TranslatablePage(QWidget):
    """Base page: a heading and a body text, both translated by key."""

    def __init__(
        self,
        translator: Translator,
        title_key: str,
        body_key: str,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self._translator = translator
        self._title_key = title_key
        self._body_key = body_key

        self.title_label = heading_label()

        self.body_label = QLabel()
        self.body_label.setWordWrap(True)
        self.body_label.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.content_layout = QVBoxLayout(self)
        self.content_layout.addWidget(self.title_label)
        self.content_layout.addWidget(self.body_label)
        self._add_content(self.content_layout)

        translator.language_changed.connect(self.retranslate)
        self.retranslate()

    def _add_content(self, layout: QVBoxLayout) -> None:
        """Add the widgets below the heading and body; override in subclasses."""
        layout.addStretch(1)

    def retranslate(self) -> None:
        """Re-apply all texts in the active language."""
        self.title_label.setText(self._translator.translate(self._title_key))
        self.body_label.setText(self._translator.translate(self._body_key))


class HomePage(TranslatablePage):
    """Welcome page describing the platform."""

    def __init__(self, translator: Translator, parent: QWidget | None = None):
        super().__init__(translator, "home.title", "home.text", parent)


class LabPage(TranslatablePage):
    """Page of one lab: its description, its guide and its tools.

    Below the description, tabs show the guide
    (``guides/<language>/<lab id>.md``, reloaded when the language changes,
    or an "under development" note), the lab's interactive tools (see
    :mod:`edge_ai_lab.gui.lab_tools`) and the student's progress. Next to
    the tabs, while the guide is shown, buttons export it as Markdown or PDF.
    """

    def __init__(
        self,
        lab: LabInfo,
        translator: Translator,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ):
        self.lab = lab
        self.guide_view: MarkdownView | None = None
        self.status_label: QLabel | None = None
        self.tabs = QTabWidget()
        self.tool_tabs: list[LazyTab] = []
        self.progress = ProgressPanel(lab.lab_id, translator)
        self._theme_manager = theme_manager
        self._guide_language: str | None = None
        self.export_md_button = QPushButton()
        self.export_md_button.clicked.connect(lambda: self._ask_export("md"))
        self.export_pdf_button = QPushButton()
        self.export_pdf_button.clicked.connect(lambda: self._ask_export("pdf"))
        super().__init__(translator, lab.title_key, lab.description_key, parent)

    def _add_content(self, layout: QVBoxLayout) -> None:
        """Add the guide (or the placeholder note) and the tool tabs."""
        if guides.guide_path(self.lab.lab_id, self._translator.language):
            self.guide_view = MarkdownView()
            guide: QWidget = self.guide_view
        else:
            self.status_label = QLabel()
            self.status_label.setStyleSheet("color: gray; font-style: italic;")
            self.status_label.setAlignment(Qt.AlignmentFlag.AlignTop)
            guide = self.status_label
        self.tabs.addTab(guide, "")
        for tool in tools_for(self.lab.lab_id):
            tab = LazyTab(tool, self._translator, self._theme_manager)
            self.tool_tabs.append(tab)
            self.tabs.addTab(tab, "")
        self.tabs.addTab(self.progress, "")
        if self.guide_view is not None:
            corner = QWidget()
            buttons = QHBoxLayout(corner)
            buttons.setContentsMargins(0, 0, 0, 2)
            buttons.addWidget(self.export_md_button)
            buttons.addWidget(self.export_pdf_button)
            self.tabs.setCornerWidget(corner)
            self.tabs.currentChanged.connect(
                lambda index: corner.setVisible(index == 0)
            )
        layout.addWidget(self.tabs, stretch=1)

    def set_student(self, student: Student | None) -> None:
        """Show ``student``'s progress and keep tool files in their workspace."""
        self.progress.set_student(student)
        for tab in self.tool_tabs:
            tab.set_student(student)

    def retranslate(self) -> None:
        """Re-apply all texts, and the guide, in the active language."""
        super().retranslate()
        language = self._translator.language
        if self.status_label is not None:
            self.status_label.setText(self._translator.translate("lab.not_implemented"))
        translate = self._translator.translate
        self.tabs.setTabText(0, translate("lab.tab.guide"))
        self.export_md_button.setText(translate("lab.export.markdown"))
        self.export_md_button.setToolTip(translate("lab.export.markdown.tip"))
        self.export_pdf_button.setText(translate("lab.export.pdf"))
        self.export_pdf_button.setToolTip(translate("lab.export.pdf.tip"))
        for index, tab in enumerate(self.tool_tabs, start=1):
            # tab titles are plain text: '&' would mark a keyboard mnemonic
            title = translate(tab.tool.title_key).replace("&", "&&")
            self.tabs.setTabText(index, title)
        self.tabs.setTabText(self.tabs.count() - 1, translate("lab.tab.progress"))
        if self.guide_view is not None and language != self._guide_language:
            text = guides.load_guide(self.lab.lab_id, language)
            self.guide_view.set_markdown(text or "")
            self._guide_language = language

    def guide_file_name(self, kind: str) -> str:
        """Return the suggested file name, e.g. ``L1_ro.pdf``."""
        return f"{self.lab.lab_id}_{self._translator.language}.{kind}"

    def export_guide(self, kind: str, path: Path) -> Path:
        """Save the guide shown, in the active language, as ``md`` or ``pdf``."""
        text = guides.load_guide(self.lab.lab_id, self._translator.language) or ""
        if kind == "pdf":
            title = (
                f"{self.lab.lab_id} – {self._translator.translate(self.lab.title_key)}"
            )
            guide_export.export_pdf(text, path, title)
        else:
            guide_export.export_markdown(text, path)
        return path

    def _ask_export(self, kind: str) -> None:
        translate = self._translator.translate
        location = QStandardPaths.StandardLocation.DocumentsLocation
        folder = Path(QStandardPaths.writableLocation(location))
        title = (
            translate("lab.export.markdown")
            if kind == "md"
            else translate("lab.export.pdf")
        )
        name, _ = QFileDialog.getSaveFileName(
            self,
            title,
            str(folder / self.guide_file_name(kind)),
            "Markdown (*.md)" if kind == "md" else "PDF (*.pdf)",
        )
        if not name:
            return
        try:
            path = self.export_guide(kind, Path(name))
        except OSError as error:
            QMessageBox.warning(
                self, title, translate("lab.export.error", message=str(error))
            )
            return
        QMessageBox.information(self, title, translate("lab.export.done", path=path))
