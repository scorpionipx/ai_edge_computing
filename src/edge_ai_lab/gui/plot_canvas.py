"""A Matplotlib figure embedded in a Qt widget, with its navigation toolbar.

Matplotlib's Qt backend has no type annotations; the few untyped calls are
kept in this module so the rest of the code stays fully type-checked.
"""

from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtGui import QPalette
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget


class PlotCanvas(QWidget):
    """A figure with zoom/pan toolbar, coloured like the active theme."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self.figure = Figure(figsize=(9, 7), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)  # type: ignore[no-untyped-call]
        self.toolbar = NavigationToolbar2QT(self.canvas, self)  # type: ignore[no-untyped-call]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

    def redraw(self) -> None:
        """Apply the theme colours and repaint."""
        self.apply_palette()
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    def apply_palette(self) -> None:
        """Colour the figure with the application palette (light or dark)."""
        palette = QApplication.palette()
        window = palette.color(QPalette.ColorRole.Window).name()
        base = palette.color(QPalette.ColorRole.Base).name()
        text = palette.color(QPalette.ColorRole.WindowText).name()
        self.figure.set_facecolor(window)
        for axis in self.figure.axes:
            axis.set_facecolor(base)
            axis.tick_params(colors=text)
            axis.title.set_color(text)
            axis.xaxis.label.set_color(text)
            axis.yaxis.label.set_color(text)
            for spine in axis.spines.values():
                spine.set_color(text)
            legend = axis.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor(base)
                for item in legend.get_texts():
                    item.set_color(text)
