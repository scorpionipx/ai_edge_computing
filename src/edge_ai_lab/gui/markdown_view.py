"""Read-only Markdown viewer with working in-document links."""

import re

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import (
    QColor,
    QDesktopServices,
    QTextBlock,
    QTextBlockFormat,
    QTextCursor,
    QTextFormat,
)
from PyQt6.QtWidgets import QTextBrowser, QWidget

_SLUG_DROP = re.compile(r"[^\w\- ]")
# Semi-transparent grey: readable on both the light and the dark theme.
CODE_BACKGROUND = QColor(128, 128, 128, 40)


def heading_anchor(text: str) -> str:
    """Return the GitHub-style anchor of a heading, e.g. ``"1-instalarea"``."""
    return _SLUG_DROP.sub("", text.strip().lower()).replace(" ", "-")


class MarkdownView(QTextBrowser):
    """Show Markdown; ``#anchor`` links scroll, web links open the browser.

    Qt does not create anchors for Markdown headings, so ``#...`` links are
    resolved here by matching each heading's GitHub-style anchor.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setOpenLinks(False)
        self.anchorClicked.connect(self.follow_link)

    def set_markdown(self, text: str) -> None:
        """Display ``text`` and scroll back to the top."""
        self.setMarkdown(text)
        self._shade_code_blocks()
        self._scroll_to(0)

    def _shade_code_blocks(self) -> None:
        """Give fenced code blocks a background so commands stand out."""
        document = self.document()
        if document is None:
            return
        shading = QTextBlockFormat()
        shading.setBackground(CODE_BACKGROUND)
        block = document.begin()
        while block.isValid():
            if block.blockFormat().hasProperty(QTextFormat.Property.BlockCodeFence):
                QTextCursor(block).mergeBlockFormat(shading)
            block = block.next()

    def _scroll_to(self, position: float) -> None:
        """Set the vertical scroll position in pixels."""
        scroll_bar = self.verticalScrollBar()
        if scroll_bar is not None:
            scroll_bar.setValue(int(position))

    def _heading_blocks(self) -> list[QTextBlock]:
        """Return the document's heading blocks, in order."""
        blocks: list[QTextBlock] = []
        document = self.document()
        if document is None:
            return blocks
        block = document.begin()
        while block.isValid():
            if block.blockFormat().headingLevel() > 0:
                blocks.append(block)
            block = block.next()
        return blocks

    def scroll_to_heading(self, anchor: str) -> bool:
        """Scroll so the heading with ``anchor`` is at the top.

        Returns:
            ``True`` if such a heading exists.
        """
        document = self.document()
        layout = document.documentLayout() if document is not None else None
        if layout is None:
            return False
        for block in self._heading_blocks():
            if heading_anchor(block.text()) == anchor:
                self._scroll_to(layout.blockBoundingRect(block).top())
                return True
        return False

    def follow_link(self, url: QUrl) -> None:
        """Handle a clicked link: in-page anchor or external web page."""
        if url.scheme() in {"http", "https"}:
            QDesktopServices.openUrl(url)
        elif url.hasFragment() and not url.path():
            self.scroll_to_heading(url.fragment())
