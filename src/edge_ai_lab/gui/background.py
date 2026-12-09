"""Run slow work (data generation, dataset export) off the GUI thread."""

from collections.abc import Callable

from PyQt6.QtCore import QObject, QThread, pyqtSignal

Progress = Callable[[int, int], None]


class Task(QThread):
    """Run ``function(progress)`` in a worker thread.

    ``function`` receives a callback it may call with ``(done, total)``; the
    calls arrive in the GUI thread as :attr:`progress` signals. The result
    or the error message arrives the same way, so receivers can update
    widgets directly.
    """

    progress = pyqtSignal(int, int)  # type: ignore[call-arg]
    succeeded = pyqtSignal(object)  # type: ignore[call-arg]
    failed = pyqtSignal(str)  # type: ignore[call-arg]

    def __init__(
        self, function: Callable[[Progress], object], parent: QObject | None = None
    ):
        super().__init__(parent)
        self._function = function

    def run(self) -> None:
        """Execute the function; called by Qt in the worker thread."""
        try:
            result = self._function(self.progress.emit)
        except Exception as error:  # reported to the user, not swallowed
            self.failed.emit(str(error))
        else:
            self.succeeded.emit(result)
