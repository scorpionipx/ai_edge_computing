"""Student accounts: folders, passwords, saved progress and the sign-in flow."""

import sqlite3

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from edge_ai_lab import guides
from edge_ai_lab.gui.main_window import DONE_MARK, HOME_PAGE, MainWindow
from edge_ai_lab.i18n import Translator
from edge_ai_lab.students import (
    DATABASE_FILE,
    GUEST_FOLDER,
    WORKSPACE_DIR,
    LabStatus,
    Student,
    StudentError,
)

PASSWORD = "parola-sigura"


def error_key(call):
    with pytest.raises(StudentError) as info:
        call()
    return info.value.key


# --- accounts -------------------------------------------------------------------


def test_create_makes_folder_database_and_workspace(tmp_path):
    student = Student.create(tmp_path, "Ion.Popescu", PASSWORD, "Ion Popescu")
    assert student.username == "ion.popescu"
    assert student.display_name == "Ion Popescu"
    assert student.folder == tmp_path / "ion.popescu"
    assert (student.folder / DATABASE_FILE).is_file()
    assert (student.folder / WORKSPACE_DIR).is_dir()
    assert student.lab_folder("L3") == student.workspace / "L3"
    assert student.lab_folder("L3").is_dir()
    student.close()


def test_password_is_stored_only_as_salted_hash(tmp_path):
    Student.create(tmp_path, "ana", PASSWORD).close()
    raw = (tmp_path / "ana" / DATABASE_FILE).read_bytes()
    assert PASSWORD.encode() not in raw
    with sqlite3.connect(tmp_path / "ana" / DATABASE_FILE) as db:
        salt, digest = db.execute("SELECT salt, password_hash FROM account").fetchone()
    assert len(salt) == 16 and len(digest) == 64


def test_invalid_accounts_are_refused(tmp_path):
    assert error_key(lambda: Student.create(tmp_path, "ab", PASSWORD)) == (
        "account.error.username"
    )
    assert error_key(lambda: Student.create(tmp_path, "ion/../x", PASSWORD)) == (
        "account.error.username"
    )
    assert error_key(lambda: Student.create(tmp_path, "ioana", "123")) == (
        "account.error.password_short"
    )
    Student.create(tmp_path, "ioana", PASSWORD).close()
    assert error_key(lambda: Student.create(tmp_path, "IOANA", PASSWORD)) == (
        "account.error.exists"
    )
    assert list(tmp_path.iterdir()) == [tmp_path / "ioana"]


def test_login_checks_the_password(tmp_path):
    Student.create(tmp_path, "mihai", PASSWORD).close()
    student = Student.login(tmp_path, " Mihai ", PASSWORD)
    assert student.username == "mihai"
    student.close()
    # Same message for a wrong password and an unknown user.
    assert error_key(lambda: Student.login(tmp_path, "mihai", "gresit")) == (
        "account.error.login"
    )
    assert error_key(lambda: Student.login(tmp_path, "nimeni", PASSWORD)) == (
        "account.error.login"
    )
    assert error_key(lambda: Student.login(tmp_path, "x", PASSWORD)) == (
        "account.error.login"
    )


def test_change_password(tmp_path):
    student = Student.create(tmp_path, "dan", PASSWORD)
    assert error_key(lambda: student.change_password("gresit", "noua-parola")) == (
        "account.error.wrong_password"
    )
    assert error_key(lambda: student.change_password(PASSWORD, "123")) == (
        "account.error.password_short"
    )
    student.change_password(PASSWORD, "noua-parola")
    student.close()
    Student.login(tmp_path, "dan", "noua-parola").close()
    with pytest.raises(StudentError):
        Student.login(tmp_path, "dan", PASSWORD)


def test_progress_survives_signing_in_again(tmp_path):
    student = Student.create(tmp_path, "elena", PASSWORD)
    assert student.status("L2") == LabStatus.NOT_STARTED
    assert student.notes("L2") == "" and student.checked("L2") == set()
    student.set_status("L2", LabStatus.IN_PROGRESS)
    student.set_notes("L2", "CRC-ul se verifică pe octeții cadrului.")
    student.set_checked("L2", 1, True)
    student.set_checked("L2", 3, True)
    student.set_checked("L2", 3, False)
    student.set_preference("last_page", "L2")
    student.close()

    student = Student.login(tmp_path, "elena", PASSWORD)
    assert student.status("L2") == LabStatus.IN_PROGRESS
    assert student.notes("L2").startswith("CRC")
    assert student.checked("L2") == {1}
    assert student.preference("last_page") == "L2"
    assert student.preference("missing", "x") == "x"
    student.close()


def test_expected_results_come_from_the_guide_table():
    results = guides.expected_results("L2", "ro")
    assert [r.number for r in results] == list(range(1, 9))
    assert results[0].check == "receptor.py --demo"  # backticks removed
    assert guides.expected_results("L9", "ro") == []


# --- sign-in flow in the window ------------------------------------------------------


@pytest.fixture
def window(theme_manager, tmp_path):
    window = MainWindow(
        Translator("ro"), theme_manager, require_login=True, students_root=tmp_path
    )
    yield window
    window.close()


def create_account(window, username="ana.ionescu", password=PASSWORD):
    login = window.login_page
    login.create_user.setText(username)
    login.create_password.setText(password)
    login.create_confirm.setText(password)
    login.create_button.click()


def sign_in(window, username="ana.ionescu", password=PASSWORD):
    window.login_page.login_user.setText(username)
    window.login_page.login_password.setText(password)
    window.login_page.login_button.click()


def test_window_starts_on_the_sign_in_screen(window):
    assert not window.showing_labs
    assert window.student is None


def test_errors_are_shown_on_the_sign_in_screen(window):
    login = window.login_page
    login.create_user.setText("ana")
    login.create_password.setText(PASSWORD)
    login.create_confirm.setText("altceva")
    login.create_button.click()
    assert login.error_label.text() == "Parolele nu coincid."
    sign_in(window, "ana", "gresit")
    assert login.error_label.text() == "Utilizator sau parolă greșită."
    assert login.login_password.text() == ""
    assert not window.showing_labs


def test_new_account_opens_the_labs(window, tmp_path):
    create_account(window)
    assert window.showing_labs
    assert window.student.folder == tmp_path / "ana.ionescu"
    assert "ana.ionescu" in window.windowTitle()
    assert "ana.ionescu" in window.status_bar.currentMessage()
    account = window.settings_page.account_panel
    assert account.workspace_value.text() == str(window.student.workspace)
    assert window.login_page.create_password.text() == ""  # not kept in memory


def test_work_resumes_after_signing_out_and_in(window, qapp):
    create_account(window)
    window.navigate("L2")
    progress = window.lab_pages["L2"].progress
    progress.notes.setPlainText("de verificat rata de baud")
    progress.checks.item(0).setCheckState(Qt.CheckState.Checked)
    assert progress.status.currentData() == LabStatus.IN_PROGRESS.value

    window.settings_page.account_panel.sign_out_button.click()  # saves the notes
    assert not window.showing_labs
    assert progress.stack.currentIndex() == 0  # nobody signed in

    sign_in(window)
    assert window.current_page_id == "L2"
    assert progress.notes.toPlainText() == "de verificat rata de baud"
    assert progress.checks.item(0).checkState() == Qt.CheckState.Checked
    assert progress.checks.item(1).checkState() == Qt.CheckState.Unchecked


def test_checking_everything_marks_the_lab_done(window):
    create_account(window)
    progress = window.lab_pages["L1"].progress
    for index in range(progress.checks.count()):
        progress.checks.item(index).setCheckState(Qt.CheckState.Checked)
    assert window.student.status("L1") == LabStatus.DONE
    assert window.sidebar.button("L1").text().endswith(DONE_MARK)
    assert not window.sidebar.button("L2").text().endswith(DONE_MARK)


def test_students_do_not_see_each_other_s_progress(window):
    create_account(window, "student1")
    window.lab_pages["L5"].progress.notes.setPlainText("notițele lui student1")
    window.sign_out()
    create_account(window, "student2")
    assert window.lab_pages["L5"].progress.notes.toPlainText() == ""
    assert window.current_page_id == HOME_PAGE


def test_lab_tools_keep_files_in_the_workspace(window, qapp):
    create_account(window, "student1")
    tab = window.lab_pages["L4"].tool_tabs[0]
    first = tab.ensure_created()
    assert first.data_dir == window.student.workspace / "L4" / "date_demo"

    window.sign_out()
    create_account(window, "student2")
    QApplication.processEvents()
    second = tab.ensure_created()
    assert second is not first
    assert second.data_dir == window.student.workspace / "L4" / "date_demo"


def test_password_change_from_settings(window, tmp_path):
    create_account(window)
    account = window.settings_page.account_panel
    account.old_password.setText(PASSWORD)
    account.new_password.setText("alta-parola")
    account.confirm_password.setText("alta-parola")
    account.change_button.click()
    assert account.message.text() == "Parola a fost schimbată."
    window.sign_out()
    sign_in(window, password="alta-parola")
    assert window.showing_labs


def test_guest_window_has_no_account(theme_manager):
    window = MainWindow(Translator("en"), theme_manager)
    assert window.showing_labs
    progress = window.lab_pages["L1"].progress
    assert progress.stack.currentIndex() == 0
    assert "Sign in" in progress.signed_out.text()
    assert window.status_bar.currentMessage() == "Ready"


def test_sign_in_fields_are_labelled(window):
    form = window.login_page.create_form
    labels = [
        form.itemAt(row, form.ItemRole.LabelRole).widget().text() for row in range(4)
    ]
    assert labels == [
        "Utilizator:",
        "Nume (opțional):",
        "Parolă:",
        "Confirmare parolă:",
    ]


def test_progress_tab_copies_the_workspace_command(window, qapp):
    create_account(window)
    progress = window.lab_pages["L3"].progress
    progress.copy_button.click()
    expected = f'export LUCRU="{window.student.workspace.as_posix()}"'
    assert QApplication.clipboard().text() == expected
    assert progress.lab_folder == window.student.workspace / "L3"


def test_l3_checklist_comes_from_its_guide(window):
    create_account(window)
    checks = window.lab_pages["L3"].progress.checks
    assert checks.count() == len(guides.expected_results("L3", "ro")) == 11


def test_checklist_follows_the_language(window):
    create_account(window)
    checks = window.lab_pages["L2"].progress.checks
    checks.item(0).setCheckState(Qt.CheckState.Checked)
    window._translator.set_language("en")
    assert "about 32 frames/s" in checks.item(0).text()
    assert checks.item(0).checkState() == Qt.CheckState.Checked  # kept by number


# --- guest mode -----------------------------------------------------------------


def test_guest_account_has_no_password_and_cannot_be_signed_in_to(tmp_path):
    guest = Student.guest(tmp_path)
    assert guest.is_guest
    assert guest.folder == tmp_path / GUEST_FOLDER
    guest.set_notes("L2", "notite")
    assert error_key(lambda: guest.change_password("", "parola-noua")) == (
        "account.error.guest_password"
    )
    guest.close()
    for name in (GUEST_FOLDER, "oaspete"):
        assert error_key(lambda n=name: Student.login(tmp_path, n, "")) == (
            "account.error.login"
        )
    again = Student.guest(tmp_path)  # same folder, progress kept
    assert again.notes("L2") == "notite"
    assert not Student.create(tmp_path, "oaspete", PASSWORD).is_guest
    again.close()


def test_guest_box_warns_and_shows_the_folder(window, tmp_path):
    login = window.login_page
    assert str(tmp_path / GUEST_FOLDER) in login.guest_warning.text()
    assert "nu este protejat de parolă" in login.guest_warning.text()
    assert login.guest_button.text() == "Continuă ca oaspete"


def test_guest_mode_asks_before_opening(window, monkeypatch):
    monkeypatch.setattr(window.login_page, "_confirm_guest", lambda: False)
    window.login_page.guest_button.click()
    assert not window.showing_labs
    monkeypatch.setattr(window.login_page, "_confirm_guest", lambda: True)
    window.login_page.guest_button.click()
    assert window.showing_labs and window.student.is_guest
    assert window.windowTitle().endswith("– Oaspete")
    assert "Mod oaspete (fără parolă)" in window.status_bar.currentMessage()
    panel = window.settings_page.account_panel
    assert panel.password_box.isHidden()
    assert not panel.guest_warning.isHidden()
    assert str(window.student.folder) in panel.guest_warning.text()
    assert panel.user_value.text() == "Oaspete"
    window.sign_out()
    create_account(window)
    assert panel.guest_warning.isHidden() and not panel.password_box.isHidden()
