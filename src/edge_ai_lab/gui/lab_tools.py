"""Interactive tools shown next to a lab's guide.

Each lab may add tabs after its guide. A tool is described by the key of its
tab title and a factory; the factory runs only when the tab is first shown,
so heavy libraries (SciPy, Matplotlib, OpenCV) are imported on demand and do
not slow down the start of the application. Tools keep their files in the
signed-in student's workspace; when another student signs in, built tools
are discarded and rebuilt for the new student.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import QStandardPaths
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from edge_ai_lab.gui.theme import ThemeManager
from edge_ai_lab.i18n import Translator
from edge_ai_lab.students import Student

L4_DATA_FOLDER = "date_demo"


@dataclass(frozen=True)
class LabTool:
    """A tab after the guide: its title key and how to build its widget."""

    title_key: str
    create: Callable[[Translator, ThemeManager | None, Student | None], QWidget]


def _preprocessing_viewer(
    translator: Translator,
    theme_manager: ThemeManager | None,
    student: Student | None,
) -> QWidget:
    from edge_ai_lab.datasets import DATASETS_DIR
    from edge_ai_lab.gui.l4_viewer import PreprocessingViewer

    data_dir = l4_data_dir(student)
    l5_folder = student.lab_folder("L5") if student else default_workspace("L5")
    return PreprocessingViewer(
        translator, theme_manager, data_dir, l5_folder / DATASETS_DIR
    )


def _l5_workbench(
    translator: Translator,
    theme_manager: ThemeManager | None,
    student: Student | None,
) -> QWidget:
    from edge_ai_lab.gui.l5_tools import L5Workbench
    from edge_ai_lab.preprocessing.demo_data import IMAGES_DIR

    workspace = student.lab_folder("L5") if student else default_workspace("L5")
    return L5Workbench(
        translator, workspace, l4_images=l4_data_dir(student) / IMAGES_DIR
    )


def _live_detection(
    translator: Translator,
    theme_manager: ThemeManager | None,
    student: Student | None,
) -> QWidget:
    from edge_ai_lab.gui.l6_live import LiveDetectionTool

    workspace = student.lab_folder("L6") if student else default_workspace("L6")
    return LiveDetectionTool(translator, workspace / "modele")


def l4_data_dir(student: Student | None) -> Path:
    """Return the folder where L4 generates its demo data."""
    if student is not None:
        return student.lab_folder("L4") / L4_DATA_FOLDER
    location = QStandardPaths.StandardLocation.AppLocalDataLocation
    return Path(QStandardPaths.writableLocation(location)) / "l4_demo"


def default_workspace(lab_id: str) -> Path:
    """Return a lab folder used when nobody is signed in."""
    location = QStandardPaths.StandardLocation.AppLocalDataLocation
    return Path(QStandardPaths.writableLocation(location)) / "fara_cont" / lab_id


LAB_TOOLS: dict[str, tuple[LabTool, ...]] = {
    "L4": (LabTool("l4.tab.viewer", _preprocessing_viewer),),
    "L5": (LabTool("l5.tab.tool", _l5_workbench),),
    "L6": (LabTool("l6.tab.live", _live_detection),),
}


def tools_for(lab_id: str) -> tuple[LabTool, ...]:
    """Return the tools of a lab (possibly none)."""
    return LAB_TOOLS.get(lab_id, ())


class LazyTab(QWidget):
    """Placeholder that builds a tool's widget the first time it is shown."""

    def __init__(
        self,
        tool: LabTool,
        translator: Translator,
        theme_manager: ThemeManager | None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)  # type: ignore[arg-type]  # stub: parent is Self
        self.tool = tool
        self._translator = translator
        self._theme_manager = theme_manager
        self.student: Student | None = None
        self.widget: QWidget | None = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

    def ensure_created(self) -> QWidget:
        """Build the tool now if needed and return it."""
        if self.widget is None:
            self.widget = self.tool.create(
                self._translator, self._theme_manager, self.student
            )
            self._layout.addWidget(self.widget)
        return self.widget

    def set_student(self, student: Student | None) -> None:
        """Use ``student``'s workspace; a tool built for another one is dropped."""
        if student is self.student:
            return
        self.student = student
        if self.widget is not None:
            self.widget.setParent(None)  # type: ignore[call-overload]
            self.widget.deleteLater()
            self.widget = None
            if self.isVisible():
                self.ensure_created()

    def showEvent(self, event: QShowEvent | None) -> None:
        """Build the tool when the tab becomes visible."""
        self.ensure_created()
        super().showEvent(event)
