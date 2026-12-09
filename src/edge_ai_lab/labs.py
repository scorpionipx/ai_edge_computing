"""Registry of the laboratory applications (L1-L7).

Each lab is described declaratively; its texts live in the i18n catalogs
under ``lab.<id>.title`` and ``lab.<id>.description``. Implementing a lab
later means providing a page widget for it, without touching the others.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LabInfo:
    """Static metadata of one laboratory application."""

    lab_id: str

    @property
    def title_key(self) -> str:
        """Return the i18n key of the lab title."""
        return f"lab.{self.lab_id}.title"

    @property
    def description_key(self) -> str:
        """Return the i18n key of the lab description."""
        return f"lab.{self.lab_id}.description"


LABS: tuple[LabInfo, ...] = tuple(LabInfo(f"L{n}") for n in range(1, 8))
