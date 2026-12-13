"""Export a lab guide as a Markdown file or as a printable PDF.

The Markdown export is the guide file itself. The PDF is laid out by Qt
(the same Markdown rendering as in the application, on A4 pages with page
numbers), so it needs no extra library and works offline on the stands. It
is always printed in dark text on white, whatever the application's theme.
"""

from pathlib import Path

from PyQt6.QtCore import QMarginsF
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QPageLayout,
    QPageSize,
    QPdfWriter,
    QTextBlockFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
)

from edge_ai_lab import __version__

PDF_RESOLUTION = 300  # dpi
PDF_FONT_PT = 10
CODE_BACKGROUND = QColor(240, 240, 240)


def export_markdown(text: str, path: Path) -> Path:
    """Write the guide's Markdown text to ``path``."""
    path.write_text(text, encoding="utf-8")
    return path


def guide_document(text: str) -> QTextDocument:
    """Lay out the Markdown text as a document for printing."""
    document = QTextDocument()
    font = QFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont))
    font.setPointSizeF(PDF_FONT_PT)
    document.setDefaultFont(font)
    document.setDefaultStyleSheet("a { color: #1a5fb4; }")
    document.setMarkdown(text)
    shading = QTextBlockFormat()
    shading.setBackground(CODE_BACKGROUND)
    block = document.begin()
    while block.isValid():
        if block.blockFormat().hasProperty(QTextFormat.Property.BlockCodeFence):
            QTextCursor(block).mergeBlockFormat(shading)
        block = block.next()
    return document


def export_pdf(text: str, path: Path, title: str = "") -> None:
    """Print the guide to an A4 PDF at ``path``.

    Qt splits the document into pages itself, with a 2 cm margin and the
    page number at the bottom of each page.
    """
    writer = QPdfWriter(str(path))
    writer.setResolution(PDF_RESOLUTION)
    writer.setTitle(title)
    writer.setCreator(f"Edge AI Lab {__version__}")
    writer.setPageLayout(
        QPageLayout(
            QPageSize(QPageSize.PageSizeId.A4),
            QPageLayout.Orientation.Portrait,
            QMarginsF(0, 0, 0, 0),
        )
    )
    guide_document(text).print(writer)
