"""Main window."""

from __future__ import annotations

import ttkbootstrap as tb

from smart_attendance.config import Config
from smart_attendance.face.detector import FaceDetector
from smart_attendance.face.embedder import FaceEmbedder
from smart_attendance.services.attendance import AttendanceService
from smart_attendance.services.enrollment import EnrollmentService
from smart_attendance.storage import JsonStore
from smart_attendance.ui.attend_view import run_attendance
from smart_attendance.ui.common import center, set_icon
from smart_attendance.ui.enroll_view import run_enrollment
from smart_attendance.ui.report_view import ReportWindow


class App:
    def __init__(self, config: Config, embedder: FaceEmbedder) -> None:
        self.config = config
        self.store = JsonStore(config.data_dir)
        self.detector = FaceDetector()
        self.enrollment = EnrollmentService(self.store, embedder)
        self.attendance = AttendanceService(self.store, embedder, config.face.threshold)

        self.window = tb.Window(title="Smart Attendance", themename="bootstrap-light",
                                size=(760, 420), resizable=(False, False))
        set_icon(self.window)
        self._build(device=embedder.device)
        center(self.window)

    def _build(self, device: str) -> None:
        root = tb.Frame(self.window, padding=30)
        root.pack(fill="both", expand=True)

        tb.Label(root, text="Smart Attendance", font=("Segoe UI", 28, "bold")).pack(pady=(30, 4))
        tb.Label(root, text="Absensi mahasiswa dengan pengenalan wajah",
                 font=("Segoe UI", 11)).pack()

        buttons = tb.Frame(root)
        buttons.pack(pady=40)
        for text, command in (
            ("Daftar Wajah", lambda: run_enrollment(self)),
            ("Ambil Absensi", lambda: run_attendance(self)),
            ("Rekap Absensi", lambda: ReportWindow(self)),
        ):
            tb.Button(buttons, text=text, width=18, padding=(10, 18),
                      command=command).pack(side="left", padx=10)

        footer = tb.Frame(self.window, padding=(12, 6))
        footer.pack(fill="x", side="bottom")
        tb.Label(footer, text="© 2022 Yasir Chaniago", font=("Segoe UI", 9)).pack(side="left")
        tb.Label(footer, text=f"Model: {self.config.face.model} · {device}",
                 font=("Segoe UI", 9)).pack(side="right")

    def run(self) -> None:
        self.window.mainloop()
