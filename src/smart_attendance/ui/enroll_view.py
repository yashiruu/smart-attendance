"""Menu 1: register a student's face."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ttkbootstrap.dialogs import Messagebox

from smart_attendance.camera import CameraError
from smart_attendance.services.enrollment import EnrollmentError, validate_new_student
from smart_attendance.ui.camera_view import EnrollmentCamera
from smart_attendance.ui.common import FormDialog

if TYPE_CHECKING:
    from smart_attendance.ui.app import App

TITLE = "Register Face"


def run_enrollment(app: App) -> None:
    values = FormDialog(app.window, TITLE, [
        ("nobp", "Student ID", False),
        ("name", "Name", False),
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
    try:
        camera = EnrollmentCamera(app.window, app.camera_index, app.detector,
                                  cfg.poses, cfg.photos_per_pose)
    except CameraError as e:
        Messagebox.show_error(str(e), TITLE, parent=app.window)
        return
    camera.run()
    if camera.error:
        Messagebox.show_error(camera.error, TITLE, parent=app.window)
        return
    if camera.faces is None:
        Messagebox.show_warning("Registration cancelled.", TITLE, parent=app.window)
        return

    try:
        app.enrollment.enroll(nobp, name, password, camera.faces)
    except EnrollmentError as e:
        Messagebox.show_error(str(e), TITLE, parent=app.window)
        return
    app.attendance.reload()
    Messagebox.show_info(f"Face data for {name} ({nobp}) saved.", TITLE,
                         parent=app.window)
