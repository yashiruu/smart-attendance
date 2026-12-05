"""Menu 2: take attendance by face, with password as fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ttkbootstrap.dialogs import Messagebox

from smart_attendance.camera import CameraError
from smart_attendance.ui.camera_view import VerificationCamera
from smart_attendance.ui.common import FormDialog

if TYPE_CHECKING:
    from smart_attendance.ui.app import App

TITLE = "Ambil Absensi"
PASSWORD_ATTEMPTS = 3


def run_attendance(app: App) -> None:
    if not app.store.load_students():
        Messagebox.show_warning(
            "Belum ada data wajah yang tersimpan.\nLakukan pendaftaran wajah terlebih dahulu.",
            TITLE, parent=app.window)
        return

    values = FormDialog(app.window, TITLE, [("nobp", "NoBP", False)]).show()
    if values is None:
        return
    nobp = values["nobp"].strip()
    if not app.attendance.has_signature(nobp):
        Messagebox.show_warning(f"NoBP {nobp} tidak ditemukan.", TITLE, parent=app.window)
        return

    cfg = app.config.verification
    try:
        camera = VerificationCamera(app.window, app.config.camera.index, app.detector,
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
        Messagebox.show_info(f"Absensi {nobp} tercatat pukul {record.time}.", TITLE,
                             parent=app.window)
    else:
        Messagebox.show_info(f"{nobp} sudah tercatat hadir hari ini.", TITLE,
                             parent=app.window)


def _password_fallback(app: App, nobp: str) -> bool:
    Messagebox.show_warning(
        "Wajah tidak cocok.\nJika NoBP sudah benar, masukkan password.", TITLE,
        parent=app.window)
    for _ in range(PASSWORD_ATTEMPTS):
        values = FormDialog(app.window, TITLE, [("password", "Password", True)]).show()
        if values is None:
            return False
        if app.attendance.check_password(nobp, values["password"]):
            return True
        Messagebox.show_error("Password salah.", TITLE, parent=app.window)
    return False
