"""Menu 2: take attendance by face, with password as fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ttkbootstrap.dialogs import Messagebox

from smart_attendance.camera import CameraError
from smart_attendance.ui.camera_view import VerificationCamera
from smart_attendance.ui.common import FormDialog

if TYPE_CHECKING:
    from smart_attendance.ui.app import App

TITLE = "Take Attendance"
PASSWORD_ATTEMPTS = 3


def run_attendance(app: App) -> None:
    if not app.store.load_students():
        Messagebox.show_warning(
            "No face data has been saved yet.\nRegister a face first.",
            TITLE, parent=app.window)
        return

    values = FormDialog(app.window, TITLE, [("nobp", "Student ID", False)]).show()
    if values is None:
        return
    nobp = values["nobp"].strip()
    if not app.attendance.has_signature(nobp):
        Messagebox.show_warning(f"Student ID {nobp} not found.", TITLE, parent=app.window)
        return

    cfg = app.config.verification
    try:
        camera = VerificationCamera(app.window, app.camera_index, app.detector,
                                    app.attendance, nobp, cfg.consecutive_matches,
                                    cfg.timeout_seconds)
    except CameraError as e:
        Messagebox.show_error(str(e), TITLE, parent=app.window)
        return
    camera.run()
    if camera.error:
        Messagebox.show_error(camera.error, TITLE, parent=app.window)
        return
    verified = camera.result
    if verified is None:
        return
    if not verified and not _password_fallback(app, nobp):
        return

    record, added = app.attendance.record(nobp)
    if added:
        Messagebox.show_info(f"Attendance for {nobp} recorded at {record.time}.", TITLE,
                             parent=app.window)
    else:
        Messagebox.show_info(f"{nobp} is already marked present today.", TITLE,
                             parent=app.window)


def _password_fallback(app: App, nobp: str) -> bool:
    Messagebox.show_warning(
        "Face did not match.\nIf the Student ID is correct, enter your password.", TITLE,
        parent=app.window)
    for _ in range(PASSWORD_ATTEMPTS):
        values = FormDialog(app.window, TITLE, [("password", "Password", True)]).show()
        if values is None:
            return False
        if app.attendance.check_password(nobp, values["password"]):
            return True
        Messagebox.show_error("Wrong password.", TITLE, parent=app.window)
    return False
