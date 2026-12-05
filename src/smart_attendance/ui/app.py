"""Main window."""

from __future__ import annotations

import threading
import tkinter as tk

import ttkbootstrap as tb
from PIL import ImageTk
from ttkbootstrap.dialogs import Messagebox

from smart_attendance.camera import CameraError, CameraInfo, list_cameras
from smart_attendance.config import Config
from smart_attendance.face.detector import FaceDetector
from smart_attendance.face.embedder import FaceEmbedder
from smart_attendance.services.attendance import AttendanceService
from smart_attendance.services.enrollment import EnrollmentService
from smart_attendance.storage import JsonStore
from smart_attendance.ui import icons
from smart_attendance.ui.attend_view import run_attendance
from smart_attendance.ui.camera_view import CameraTest
from smart_attendance.ui.common import center, set_icon
from smart_attendance.ui.enroll_view import run_enrollment
from smart_attendance.ui.report_view import ReportWindow
from smart_attendance.ui.students_view import StudentsWindow
from smart_attendance.ui.theme import DARK_THEME, LIGHT_THEME, apply_title_bar, resolve_theme

THEME_ICON_SIZE = 22
DETECT_POLL_MS = 100


class App:
    def __init__(self, config: Config, embedder: FaceEmbedder) -> None:
        self.config = config
        self.embedder = embedder
        self.store = JsonStore(config.data_dir)
        self.detector = FaceDetector()
        self.enrollment = EnrollmentService(self.store, embedder)
        self.attendance = AttendanceService(self.store, embedder, config.face.threshold)
        self.developer = config.app.developer_mode
        self.camera_index = config.camera.index
        self.cameras: list[CameraInfo] = []
        self._detected: list[CameraInfo] | None = None

        height = 570 if self.developer else 470
        self.window = tb.Window(title="Smart Attendance",
                                themename=resolve_theme(config.app.theme),
                                size=(760, height), resizable=(False, False))
        set_icon(self.window)
        self._build()
        center(self.window)
        self.detect_cameras()

    def _build(self) -> None:
        root = tb.Frame(self.window, padding=30)
        root.pack(fill="both", expand=True)

        tb.Label(root, text="Smart Attendance", font=("Segoe UI", 28, "bold")).pack(pady=(30, 4))
        tb.Label(root, text="Student attendance with face recognition",
                 font=("Segoe UI", 11)).pack()

        buttons = tb.Frame(root)
        buttons.pack(pady=(40, 0))
        for text, command in (
            ("Register Face", lambda: run_enrollment(self)),
            ("Take Attendance", lambda: run_attendance(self)),
            ("Attendance Report", lambda: ReportWindow(self)),
        ):
            tb.Button(buttons, text=text, width=18, padding=(10, 18),
                      command=command).pack(side="left", padx=10)
        # Buttons that open the camera stay disabled until cameras are found.
        self.camera_buttons = list(buttons.winfo_children())[:2]

        picker = tb.Frame(root)
        picker.pack(pady=(24, 0))
        tb.Label(picker, text="Camera").pack(side="left", padx=(0, 8))
        self.camera_var = tk.StringVar(value="Looking for cameras...")
        self.camera_combo = tb.Combobox(picker, textvariable=self.camera_var, width=28,
                                        state="disabled")
        self.camera_combo.pack(side="left")
        self.camera_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_camera_selected())
        self.rescan_button = tb.Button(picker, text="Rescan", bootstyle="secondary-outline",
                                       command=self.detect_cameras)
        self.rescan_button.pack(side="left", padx=(8, 0))

        if self.developer:
            dev = tb.Labelframe(root, text="Developer Mode", padding=(12, 8))
            dev.pack(pady=(28, 0))
            for text, command in (
                ("Camera Test", self.open_camera_test),
                ("Students", lambda: StudentsWindow(self)),
            ):
                tb.Button(dev, text=text, width=18, bootstyle="warning",
                          command=command).pack(side="left", padx=8)
            self.camera_buttons.append(dev.winfo_children()[0])

        footer = tb.Frame(self.window, padding=(12, 6))
        footer.pack(fill="x", side="bottom")
        tb.Label(footer, text="© 2022 Yasir Chaniago", font=("Segoe UI", 9)).pack(side="left")
        tb.Label(footer, text=f"Model: {self.config.face.model} · {self.embedder.device}",
                 font=("Segoe UI", 9)).pack(side="right")

        # Theme toggle: an icon in the top-right corner. It shows what a click
        # switches to (moon in light mode, sun in dark mode).
        self._theme_icons = {
            "to_dark": ImageTk.PhotoImage(icons.moon(THEME_ICON_SIZE, "#343a40")),
            "to_light": ImageTk.PhotoImage(icons.sun(THEME_ICON_SIZE, "#ffc107")),
        }
        self.theme_button = tb.Button(self.window, bootstyle="secondary-ghost", padding=6,
                                      cursor="hand2", takefocus=False,
                                      command=self.toggle_theme)
        self.theme_button.place(relx=1.0, x=-10, y=10, anchor="ne")
        self.theme_tooltip = tb.ToolTip(self.theme_button, text="")
        self._update_theme_button()

    # Theme ----------------------------------------------------------------

    @property
    def dark(self) -> bool:
        return self.window.style.theme.name == DARK_THEME

    def toggle_theme(self) -> None:
        """Switch light/dark for this session; the default comes from [app] theme."""
        self.window.style.theme_use(LIGHT_THEME if self.dark else DARK_THEME)
        for win in (self.window, *self.window.winfo_children()):
            if isinstance(win, tk.Toplevel | tk.Tk):
                apply_title_bar(win, self.dark)
        self._update_theme_button()

    def _update_theme_button(self) -> None:
        icon = self._theme_icons["to_light" if self.dark else "to_dark"]
        self.theme_button.configure(image=icon)
        self.theme_tooltip.text = "Switch to light mode" if self.dark else "Switch to dark mode"

    # Camera selection -----------------------------------------------------

    def detect_cameras(self) -> None:
        """Probe camera indices in a background thread; the UI stays responsive."""
        self.camera_combo.configure(state="disabled")
        self.rescan_button.configure(state="disabled")
        self.camera_var.set("Looking for cameras...")
        for button in self.camera_buttons:
            button.configure(state="disabled")
        self._detected = None

        def work() -> None:
            self._detected = list_cameras()

        threading.Thread(target=work, daemon=True).start()
        self.window.after(DETECT_POLL_MS, self._wait_for_cameras)

    def _wait_for_cameras(self) -> None:
        # Tk is not thread-safe, so the worker only sets a value and Tk polls for it.
        if self._detected is None:
            self.window.after(DETECT_POLL_MS, self._wait_for_cameras)
            return
        self.cameras = self._detected
        self.rescan_button.configure(state="normal")
        if not self.cameras:
            self.camera_var.set("No camera found")
            return
        indices = [c.index for c in self.cameras]
        if self.camera_index not in indices:  # configured camera missing: use the first
            self.camera_index = indices[0]
        self.camera_combo.configure(values=[c.label for c in self.cameras], state="readonly")
        self.camera_combo.current(indices.index(self.camera_index))
        for button in self.camera_buttons:
            button.configure(state="normal")

    def _on_camera_selected(self) -> None:
        self.camera_index = self.cameras[self.camera_combo.current()].index
        self.camera_combo.selection_clear()

    # Developer tools ------------------------------------------------------

    def open_camera_test(self) -> None:
        names = {nobp: s.name for nobp, s in self.store.load_students().items()}
        try:
            dialog = CameraTest(self.window, self.camera_index, self.detector,
                                self.embedder, self.store.load_embeddings(), names,
                                self.config.face.threshold,
                                mode=self.config.developer.camera_test_mode)
        except CameraError as e:
            Messagebox.show_error(str(e), "Camera Test", parent=self.window)
            return
        dialog.run()
        if dialog.error:
            Messagebox.show_error(dialog.error, "Camera Test", parent=self.window)

    def run(self) -> None:
        self.window.mainloop()
