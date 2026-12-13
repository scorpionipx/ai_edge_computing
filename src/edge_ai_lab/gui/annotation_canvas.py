"""An image with editable bounding boxes, in the spirit of LabelImg.

Drag on the image to draw a box of the current class; click a box to select
it, drag it to move it or drag one of its corners to resize it. Boxes are
kept as relative corners ``(x1, y1, x2, y2)`` in 0–1, so they do not depend
on the size of the widget or of the image.
"""

from dataclasses import dataclass

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from edge_ai_lab.datasets import Row

MIN_SIZE_PX = 4  # smaller drags are clicks, not boxes
HANDLE_PX = 7  # how close to a corner a press must be to resize


def class_color(index: int) -> QColor:
    """Return a distinct colour for a class index."""
    return QColor.fromHsv((index * 67) % 360, 220, 230)


@dataclass
class Box:
    """A box of class ``cls`` with relative corners."""

    cls: int
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_row(cls, row: Row) -> "Box":
        """Build from a YOLO row ``(class, cx, cy, w, h)``."""
        c, cx, cy, w, h = row
        return cls(c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def to_row(self) -> Row:
        """Return the YOLO row, clipped to the image."""
        x1, x2 = sorted((min(max(self.x1, 0.0), 1.0), min(max(self.x2, 0.0), 1.0)))
        y1, y2 = sorted((min(max(self.y1, 0.0), 1.0), min(max(self.y2, 0.0), 1.0)))
        return (self.cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)

    def normalized(self) -> "Box":
        """Return the same box with ``x1 <= x2`` and ``y1 <= y2``."""
        x1, x2 = sorted((self.x1, self.x2))
        y1, y2 = sorted((self.y1, self.y2))
        return Box(self.cls, x1, y1, x2, y2)


class AnnotationCanvas(QWidget):
    """Shows an image and lets the user draw, select, move and resize boxes."""

    boxes_changed = pyqtSignal()  # type: ignore[call-arg]
    selection_changed = pyqtSignal(int)  # type: ignore[call-arg]

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.pixmap: QPixmap | None = None
        self.boxes: list[Box] = []
        self.class_names: list[str] = []
        self.current_class = 0
        self.selected = -1
        self._drag: tuple[str, int, QPointF, Box] | None = None  # mode, box, start
        self._draft: Box | None = None

    # --- content ---------------------------------------------------------------

    def set_image(self, pixmap: QPixmap | None, rows: list[Row]) -> None:
        """Show a new image with its annotations."""
        self.pixmap = pixmap
        self.boxes = [Box.from_row(r) for r in rows]
        self._drag = None
        self._draft = None
        self.select(-1)
        self.update()

    def rows(self) -> list[Row]:
        """Return the boxes as YOLO rows."""
        return [b.to_row() for b in self.boxes]

    def select(self, index: int) -> None:
        """Select a box (-1: none)."""
        index = index if 0 <= index < len(self.boxes) else -1
        if index != self.selected:
            self.selected = index
            self.selection_changed.emit(index)
        self.update()

    def delete_selected(self) -> None:
        """Remove the selected box."""
        if self.selected >= 0:
            del self.boxes[self.selected]
            self.selected = -1
            self.selection_changed.emit(-1)
            self.boxes_changed.emit()
            self.update()

    def set_selected_class(self, cls: int) -> None:
        """Give the selected box another class."""
        if self.selected >= 0 and self.boxes[self.selected].cls != cls:
            self.boxes[self.selected].cls = cls
            self.boxes_changed.emit()
            self.update()

    def add_box(self, box: Box) -> None:
        """Append a box (used by the mouse and by tests) and select it."""
        self.boxes.append(box.normalized())
        self.boxes_changed.emit()
        self.select(len(self.boxes) - 1)

    # --- geometry -----------------------------------------------------------------

    def image_rect(self) -> QRectF:
        """Return where the image is drawn (centred, aspect ratio kept)."""
        if self.pixmap is None or self.pixmap.isNull():
            return QRectF()
        scale = min(
            self.width() / self.pixmap.width(), self.height() / self.pixmap.height()
        )
        w, h = self.pixmap.width() * scale, self.pixmap.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def to_relative(self, point: QPointF) -> QPointF:
        """Convert a widget position to relative image coordinates (clipped)."""
        rect = self.image_rect()
        if rect.isEmpty():
            return QPointF()
        x = (point.x() - rect.x()) / rect.width()
        y = (point.y() - rect.y()) / rect.height()
        return QPointF(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))

    def to_widget(self, box: Box) -> QRectF:
        """Return the widget rectangle of a box."""
        rect = self.image_rect()
        b = box.normalized()
        return QRectF(
            rect.x() + b.x1 * rect.width(),
            rect.y() + b.y1 * rect.height(),
            (b.x2 - b.x1) * rect.width(),
            (b.y2 - b.y1) * rect.height(),
        )

    def _corner_at(self, point: QPointF) -> int:
        """Return the corner (0–3) of the selected box under ``point``, or -1."""
        if self.selected < 0:
            return -1
        r = self.to_widget(self.boxes[self.selected])
        corners = (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight())
        for number, corner in enumerate(corners):
            if (corner - point).manhattanLength() <= 2 * HANDLE_PX:
                return number
        return -1

    def _box_at(self, point: QPointF) -> int:
        """Return the smallest box containing ``point``, or -1."""
        hits = [
            (r.width() * r.height(), i)
            for i, b in enumerate(self.boxes)
            if (r := self.to_widget(b)).contains(point)
        ]
        return min(hits)[1] if hits else -1

    # --- mouse ----------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        """Start drawing, moving or resizing."""
        if event is None or self.pixmap is None:
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        point = event.position()
        corner = self._corner_at(point)
        if corner >= 0:
            box = self.boxes[self.selected].normalized()
            self._drag = (f"corner{corner}", self.selected, point, box)
            return
        hit = self._box_at(point)
        if hit >= 0:
            self.select(hit)
            self._drag = ("move", hit, point, Box(**vars(self.boxes[hit])))
            return
        self.select(-1)
        start = self.to_relative(point)
        self._draft = Box(
            self.current_class, start.x(), start.y(), start.x(), start.y()
        )
        self._drag = ("draw", -1, point, self._draft)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        """Update the box being drawn, moved or resized; set the cursor."""
        if event is None:
            return
        point = event.position()
        if self._drag is None:
            if self._corner_at(point) >= 0:
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            elif self._box_at(point) >= 0:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)
            return
        mode, index, start, original = self._drag
        here = self.to_relative(point)
        if mode == "draw" and self._draft is not None:
            self._draft.x2, self._draft.y2 = here.x(), here.y()
        elif mode == "move":
            origin = self.to_relative(start)
            dx = min(max(here.x() - origin.x(), -original.x1), 1 - original.x2)
            dy = min(max(here.y() - origin.y(), -original.y1), 1 - original.y2)
            self.boxes[index] = Box(
                original.cls,
                original.x1 + dx,
                original.y1 + dy,
                original.x2 + dx,
                original.y2 + dy,
            )
        else:
            corner = int(mode[-1])
            box = Box(**vars(original))
            if corner in (0, 2):
                box.x1 = here.x()
            else:
                box.x2 = here.x()
            if corner in (0, 1):
                box.y1 = here.y()
            else:
                box.y2 = here.y()
            self.boxes[index] = box
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        """Finish the current drag."""
        if event is None or self._drag is None:
            return
        mode, index, start, original = self._drag
        self._drag = None
        moved = (event.position() - start).manhattanLength() >= MIN_SIZE_PX
        if mode == "draw":
            draft, self._draft = self._draft, None
            if draft is not None and moved:
                rect = self.to_widget(draft)
                if min(rect.width(), rect.height()) >= MIN_SIZE_PX:
                    self.add_box(draft)
        elif moved:
            self.boxes[index] = self.boxes[index].normalized()
            self.boxes_changed.emit()
        else:
            self.boxes[index] = original
        self.update()

    # --- drawing --------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """Draw the image, the boxes with their class names and the draft."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        rect = self.image_rect()
        if self.pixmap is not None and not rect.isEmpty():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(rect, self.pixmap, QRectF(self.pixmap.rect()))
        for index, box in enumerate(self.boxes):
            self._draw_box(painter, box, selected=index == self.selected)
        if self._draft is not None:
            self._draw_box(painter, self._draft, selected=False, dashed=True)
        painter.end()

    def _draw_box(
        self, painter: QPainter, box: Box, *, selected: bool, dashed: bool = False
    ) -> None:
        color = class_color(box.cls)
        pen = QPen(color, 3 if selected else 2)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(60 if selected else 25)
        r = self.to_widget(box)
        painter.fillRect(r, fill)
        painter.drawRect(r)
        name = (
            self.class_names[box.cls]
            if 0 <= box.cls < len(self.class_names)
            else f"? {box.cls}"
        )
        metrics = painter.fontMetrics()
        label = QRectF(
            r.x(),
            r.y() - metrics.height() - 2,
            metrics.horizontalAdvance(name) + 8,
            metrics.height() + 2,
        )
        if label.y() < 0:
            label.moveTop(r.y())
        painter.fillRect(label, color)
        painter.setPen(QColor("black"))
        painter.drawText(label, Qt.AlignmentFlag.AlignCenter, name)
        if selected:
            painter.setPen(QPen(color, 1))
            for corner in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()):
                painter.fillRect(
                    QRectF(corner.x() - 4, corner.y() - 4, 8, 8), QColor("white")
                )
                painter.drawRect(QRectF(corner.x() - 4, corner.y() - 4, 8, 8))
