"""Main window: a single-page shell with a navigation sidebar.

Everything happens inside one window, without menus or popups: selecting
an entry in the sidebar swaps the page shown in the content area. Pages are
addressed by an id (``"home"``, ``"L1"`` ... ``"L7"``, ``"settings"``) through
:meth:`MainWindow.navigate`, so other parts of the platform can switch pages
without knowing the sidebar layout.

With ``require_login`` the window first shows the sign-in screen; the labs
appear once a student signs in, on the page where they left off, and the
sign-in screen returns when they sign out.
"""

from pathlib import Path

from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QMainWindow,
    QStackedWidget,
    QStatusBar,
    QWidget,
)

from edge_ai_lab.gui.account_panel import display_name
from edge_ai_lab.gui.login_page import LoginPage
from edge_ai_lab.gui.pages import HomePage, LabPage
from edge_ai_lab.gui.settings_page import SettingsPage
from edge_ai_lab.gui.sidebar import Sidebar
from edge_ai_lab.gui.theme import ThemeManager
from edge_ai_lab.i18n import Translator
from edge_ai_lab.labs import LABS
from edge_ai_lab.students import LabStatus, Student, default_root

HOME_PAGE = "home"
SETTINGS_PAGE = "settings"
LAST_PAGE_KEY = "last_page"
DONE_MARK = "  ✓"


class MainWindow(QMainWindow):
    """Top-level window hosting every page behind a navigation sidebar."""

    def __init__(
        self,
        translator: Translator,
        theme_manager: ThemeManager,
        parent: QWidget | None = None,
        *,
        require_login: bool = False,
        students_root: Path | None = None,
    ):
        super().__init__(parent)
        self._translator = translator
        self.student: Student | None = None
        self.resize(1024, 640)

        self._nav_keys: dict[str, str] = {}
        self._pages: dict[str, QWidget] = {}
        self.lab_pages: dict[str, LabPage] = {}
        self.sidebar = Sidebar()
        self.pages = QStackedWidget()

        self.settings_page = SettingsPage(translator, theme_manager)
        self._add_page(HOME_PAGE, "nav.home", HomePage(translator))
        for lab in LABS:
            page = LabPage(lab, translator, theme_manager)
            page.progress.status_changed.connect(lambda *_: self.retranslate())
            self.lab_pages[lab.lab_id] = page
            self._add_page(lab.lab_id, lab.title_key, page)
        self._add_page(
            SETTINGS_PAGE, "nav.settings", self.settings_page, pinned_bottom=True
        )
        self.sidebar.page_selected.connect(self.navigate)
        theme_manager.theme_changed.connect(self.sidebar.refresh_style)
        self.settings_page.account_panel.sign_out_requested.connect(self.sign_out)

        self.workspace = QWidget()
        layout = QHBoxLayout(self.workspace)
        layout.addWidget(self.sidebar)
        layout.addWidget(self.pages, stretch=1)
        self.login_page = LoginPage(translator, students_root or default_root())
        self.login_page.signed_in.connect(self.sign_in)
        self.screens = QStackedWidget()
        self.screens.addWidget(self.login_page)
        self.screens.addWidget(self.workspace)
        self.setCentralWidget(self.screens)

        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        translator.language_changed.connect(self.retranslate)
        self.navigate(HOME_PAGE)
        self.screens.setCurrentWidget(
            self.login_page if require_login else self.workspace
        )
        self.retranslate()

    def _add_page(
        self,
        page_id: str,
        nav_key: str,
        page: QWidget,
        *,
        pinned_bottom: bool = False,
    ) -> None:
        """Register ``page`` under ``page_id`` with a sidebar entry."""
        self._nav_keys[page_id] = nav_key
        self._pages[page_id] = page
        self.sidebar.add_entry(page_id, pinned_bottom=pinned_bottom)
        self.pages.addWidget(page)

    @property
    def page_ids(self) -> list[str]:
        """Return the ids of all pages, in sidebar order."""
        return self.sidebar.page_ids

    @property
    def current_page_id(self) -> str:
        """Return the id of the page currently shown."""
        return self.sidebar.current_page_id or HOME_PAGE

    @property
    def showing_labs(self) -> bool:
        """Return whether the labs are shown (not the sign-in screen)."""
        return self.screens.currentWidget() is self.workspace

    def navigate(self, page_id: str) -> None:
        """Show the page registered as ``page_id``.

        Raises:
            KeyError: If no page has that id.
        """
        page = self._pages[page_id]
        self.sidebar.set_current(page_id)
        self.pages.setCurrentWidget(page)
        if self.student is not None:
            self.student.set_preference(LAST_PAGE_KEY, page_id)

    def sign_in(self, student: Student) -> None:
        """Show the labs with ``student``'s progress, where they left off."""
        self._close_student()
        self.student = student
        for page in self.lab_pages.values():
            page.set_student(student)
        self.settings_page.account_panel.set_student(student)
        last = student.preference(LAST_PAGE_KEY, HOME_PAGE)
        self.navigate(last if last in self._pages else HOME_PAGE)
        self.screens.setCurrentWidget(self.workspace)
        self.retranslate()

    def sign_out(self) -> None:
        """Save everything, close the account and return to the sign-in screen."""
        self._close_student()
        self.screens.setCurrentWidget(self.login_page)
        self.retranslate()

    def _close_student(self) -> None:
        if self.student is None:
            return
        for page in self.lab_pages.values():
            page.set_student(None)  # saves pending notes first
        self.settings_page.account_panel.set_student(None)
        self.student.close()
        self.student = None

    def closeEvent(self, event: QCloseEvent | None) -> None:
        """Save the student's progress before the window closes."""
        self._close_student()
        super().closeEvent(event)

    def retranslate(self) -> None:
        """Re-apply all window-level texts in the active language."""
        translate = self._translator.translate
        title = translate("app.title")
        if self.student is not None:
            title += f" – {display_name(self._translator, self.student)}"
        self.setWindowTitle(title)
        for page_id, key in self._nav_keys.items():
            done = (
                self.student is not None
                and page_id in self.lab_pages
                and self.student.status(page_id) == LabStatus.DONE
            )
            self.sidebar.button(page_id).setText(
                translate(key) + (DONE_MARK if done else "")
            )
        if self.student is not None and self.student.is_guest:
            message = translate("status.guest", path=self.student.workspace)
        elif self.student is not None:
            message = translate(
                "status.signed_in",
                user=self.student.username,
                path=self.student.workspace,
            )
        else:
            message = translate("status.ready")
        self.status_bar.showMessage(message)
