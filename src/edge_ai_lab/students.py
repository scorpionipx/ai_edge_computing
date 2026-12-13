"""Student accounts: a personal folder, a progress database and a workspace.

Each student creates an account on the stand with a username and password.
The account is a folder ``<root>/<username>/`` holding:

- ``progres.sqlite``: the account (password hash) and the progress through
  the labs (status, checked expected results, notes, last page);
- ``workspace/``: the files of the labs, one subfolder per lab.

Signing in again opens the same folder, so work resumes where it was left.
The password keeps students on a shared stand apart; it is not protection
against someone with access to the operating-system account, who can read
the folders directly.
"""

import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime
from enum import Enum
from pathlib import Path

from PyQt6.QtCore import QStandardPaths

DATABASE_FILE = "progres.sqlite"
# Folder of the shared guest account. A username must start with a letter or
# a digit, so no student account can have this name or sign in to it.
GUEST_FOLDER = "_oaspete"
WORKSPACE_DIR = "workspace"
USERNAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{2,31}")
MIN_PASSWORD_LENGTH = 6
# scrypt parameters: about 16 MB and a few tens of ms per check on the Pi 5,
# so guessing passwords from a copy of the database is slow.
SCRYPT = {"n": 2**14, "r": 8, "p": 1}

SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    username TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    salt BLOB NOT NULL,
    password_hash BLOB NOT NULL,
    created TEXT NOT NULL,
    last_login TEXT
);
CREATE TABLE IF NOT EXISTS lab_progress (
    lab TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'not_started',
    notes TEXT NOT NULL DEFAULT '',
    updated TEXT
);
CREATE TABLE IF NOT EXISTS checks (
    lab TEXT NOT NULL,
    number INTEGER NOT NULL,
    updated TEXT NOT NULL,
    PRIMARY KEY (lab, number)
);
CREATE TABLE IF NOT EXISTS preferences (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class LabStatus(Enum):
    """How far a student got with a lab."""

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    DONE = "done"

    @property
    def label_key(self) -> str:
        """Return the i18n key of the status name."""
        return f"progress.status.{self.value}"


class StudentError(Exception):
    """A failed account operation; ``key`` is the i18n key of the message."""

    def __init__(self, key: str):
        super().__init__(key)
        self.key = key


def default_root() -> Path:
    """Return the folder that holds the accounts of all students."""
    location = QStandardPaths.StandardLocation.AppLocalDataLocation
    return Path(QStandardPaths.writableLocation(location)) / "studenti"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **SCRYPT)


def normalize_username(username: str) -> str:
    """Return the username as stored, or raise if it is not valid."""
    name = username.strip().lower()
    if not USERNAME_PATTERN.fullmatch(name):
        raise StudentError("account.error.username")
    return name


class Student:
    """An open student account. Create with :meth:`create` or :meth:`login`."""

    def __init__(self, folder: Path, connection: sqlite3.Connection):
        self.folder = folder
        self._db = connection
        row = self._db.execute(
            "SELECT username, display_name FROM account WHERE id = 1"
        ).fetchone()
        self.username: str = row[0]
        self.display_name: str = row[1]
        self.workspace.mkdir(exist_ok=True)

    # --- opening ---------------------------------------------------------------

    @classmethod
    def create(
        cls, root: Path, username: str, password: str, display_name: str = ""
    ) -> "Student":
        """Create the folder, database and workspace of a new account."""
        name = normalize_username(username)
        if len(password) < MIN_PASSWORD_LENGTH:
            raise StudentError("account.error.password_short")
        folder = root / name
        if (folder / DATABASE_FILE).exists():
            raise StudentError("account.error.exists")
        folder.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(folder / DATABASE_FILE)
        salt = secrets.token_bytes(16)
        with connection:
            connection.executescript(SCHEMA)
            connection.execute(
                "INSERT INTO account (id, username, display_name, salt,"
                " password_hash, created, last_login) VALUES (1, ?, ?, ?, ?, ?, ?)",
                (
                    name,
                    display_name.strip(),
                    salt,
                    _hash(password, salt),
                    _now(),
                    _now(),
                ),
            )
        return cls(folder, connection)

    @classmethod
    def login(cls, root: Path, username: str, password: str) -> "Student":
        """Open an existing account after checking its password."""
        try:
            name = normalize_username(username)
        except StudentError:
            raise StudentError("account.error.login") from None
        path = root / name / DATABASE_FILE
        if not path.exists():
            _hash(password, b"0" * 16)  # same duration as for an existing account
            raise StudentError("account.error.login")
        connection = sqlite3.connect(path)
        connection.executescript(SCHEMA)  # adds tables of newer versions
        salt, stored = connection.execute(
            "SELECT salt, password_hash FROM account WHERE id = 1"
        ).fetchone()
        if not hmac.compare_digest(_hash(password, salt), stored):
            connection.close()
            raise StudentError("account.error.login")
        with connection:
            connection.execute(
                "UPDATE account SET last_login = ? WHERE id = 1", (_now(),)
            )
        return cls(root / name, connection)

    @classmethod
    def guest(cls, root: Path) -> "Student":
        """Open the guest account, creating it the first time.

        The guest account has no password: anyone using the computer can
        open it, so its files are not protected in any way.
        """
        folder = root / GUEST_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(folder / DATABASE_FILE)
        with connection:
            connection.executescript(SCHEMA)
            connection.execute(
                "INSERT INTO account (id, username, display_name, salt,"
                " password_hash, created, last_login) VALUES (1, ?, '', x'', x'', ?, ?)"
                " ON CONFLICT (id) DO UPDATE SET last_login = excluded.last_login",
                (GUEST_FOLDER, _now(), _now()),
            )
        return cls(folder, connection)

    @property
    def is_guest(self) -> bool:
        """Return whether this is the shared guest account (no password)."""
        return self.folder.name == GUEST_FOLDER

    def change_password(self, old: str, new: str) -> None:
        """Replace the password, after checking the current one."""
        if self.is_guest:
            raise StudentError("account.error.guest_password")
        salt, stored = self._db.execute(
            "SELECT salt, password_hash FROM account WHERE id = 1"
        ).fetchone()
        if not hmac.compare_digest(_hash(old, salt), stored):
            raise StudentError("account.error.wrong_password")
        if len(new) < MIN_PASSWORD_LENGTH:
            raise StudentError("account.error.password_short")
        salt = secrets.token_bytes(16)
        with self._db:
            self._db.execute(
                "UPDATE account SET salt = ?, password_hash = ? WHERE id = 1",
                (salt, _hash(new, salt)),
            )

    def close(self) -> None:
        """Close the database; the object must not be used afterwards."""
        self._db.close()

    # --- folders ---------------------------------------------------------------

    @property
    def database(self) -> Path:
        """Return the path of the progress database."""
        return self.folder / DATABASE_FILE

    @property
    def workspace(self) -> Path:
        """Return the student's work folder."""
        return self.folder / WORKSPACE_DIR

    def lab_folder(self, lab_id: str) -> Path:
        """Return (and create) the work folder of one lab."""
        folder = self.workspace / lab_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    # --- progress --------------------------------------------------------------

    def _ensure_lab(self, lab_id: str) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO lab_progress (lab, updated) VALUES (?, ?)",
            (lab_id, _now()),
        )

    def status(self, lab_id: str) -> LabStatus:
        """Return the status of a lab."""
        row = self._db.execute(
            "SELECT status FROM lab_progress WHERE lab = ?", (lab_id,)
        ).fetchone()
        return LabStatus(row[0]) if row else LabStatus.NOT_STARTED

    def set_status(self, lab_id: str, status: LabStatus) -> None:
        """Store the status of a lab."""
        with self._db:
            self._ensure_lab(lab_id)
            self._db.execute(
                "UPDATE lab_progress SET status = ?, updated = ? WHERE lab = ?",
                (status.value, _now(), lab_id),
            )

    def notes(self, lab_id: str) -> str:
        """Return the student's notes for a lab."""
        row = self._db.execute(
            "SELECT notes FROM lab_progress WHERE lab = ?", (lab_id,)
        ).fetchone()
        return str(row[0]) if row else ""

    def set_notes(self, lab_id: str, text: str) -> None:
        """Store the student's notes for a lab."""
        with self._db:
            self._ensure_lab(lab_id)
            self._db.execute(
                "UPDATE lab_progress SET notes = ?, updated = ? WHERE lab = ?",
                (text, _now(), lab_id),
            )

    def checked(self, lab_id: str) -> set[int]:
        """Return the numbers of the expected results checked in a lab."""
        rows = self._db.execute("SELECT number FROM checks WHERE lab = ?", (lab_id,))
        return {int(row[0]) for row in rows}

    def set_checked(self, lab_id: str, number: int, checked: bool) -> None:
        """Check or uncheck one expected result of a lab."""
        with self._db:
            if checked:
                self._db.execute(
                    "INSERT OR REPLACE INTO checks (lab, number, updated)"
                    " VALUES (?, ?, ?)",
                    (lab_id, number, _now()),
                )
            else:
                self._db.execute(
                    "DELETE FROM checks WHERE lab = ? AND number = ?", (lab_id, number)
                )

    def preference(self, key: str, default: str = "") -> str:
        """Return a stored preference (for example the last page)."""
        row = self._db.execute(
            "SELECT value FROM preferences WHERE key = ?", (key,)
        ).fetchone()
        return str(row[0]) if row else default

    def set_preference(self, key: str, value: str) -> None:
        """Store a preference."""
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO preferences (key, value) VALUES (?, ?)",
                (key, value),
            )
