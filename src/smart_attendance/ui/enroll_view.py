"""Menu 1: register a student's face."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ttkbootstrap.dialogs import Messagebox

from smart_attendance.camera import CameraError
from smart_attendance.services.enrollment import EnrollmentError, validate_new_student
from smart_attendance.ui.camera_window import capture_enrollment_faces
from smart_attendance.ui.common import FormDialog

if TYPE_CHECKING:
    from smart_attendance.ui.app import App

TITLE = "Daftar Wajah"


def run_enrollment(app: App) -> None:
    values = FormDialog(app.window, TITLE, [
        ("nobp", "NoBP", False),
        ("name", "Nama", False),
        ("password", "Password", True),
    ]).show()
    if values is None:
        return
    nobp, name, password = values["nobp"].strip(), values["name"].strip(), values["password"]

    try:
        validate_new_student(app.store, nobp, name, password)
    except EnrollmentError as e:
        Messagebox.show_error(str(e), TITLE, parent=app.window)
        return

    cfg = app.config.enrollment
    Messagebox.show_info(
        f"Kamera akan terbuka. Ambil {cfg.photos_per_pose} foto untuk setiap pose: "
        f"{', '.join(cfg.poses)}.\n\nTekan Enter untuk mengambil foto, Esc untuk batal.",
        TITLE, parent=app.window,
    )
    try:
        faces = capture_enrollment_faces(app.config.camera.index, app.detector,
                                         cfg.poses, cfg.photos_per_pose)
    except CameraError as e:
        Messagebox.show_error(str(e), TITLE, parent=app.window)
        return
    if faces is None:
        Messagebox.show_warning("Pendaftaran dibatalkan.", TITLE, parent=app.window)
        return

    try:
        app.enrollment.enroll(nobp, name, password, faces)
    except EnrollmentError as e:
        Messagebox.show_error(str(e), TITLE, parent=app.window)
        return
    app.attendance.reload()
    Messagebox.show_info(f"Data wajah {name} ({nobp}) berhasil disimpan.", TITLE,
                         parent=app.window)
