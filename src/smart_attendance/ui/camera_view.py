"""Camera preview inside the app window (Tk + Pillow), for enrollment and verification.

A dialog opens the camera, then a Tk `after` loop reads a frame, processes it
and shows it. Closing the dialog always releases the camera.
"""

from __future__ import annotations

import time
import tkinter as tk

import cv2
import numpy as np
import ttkbootstrap as tb
from PIL import Image, ImageTk

from smart_attendance.camera import Camera, CameraError
from smart_attendance.face.detector import Box, FaceDetector, crop_face
from smart_attendance.services.attendance import AttendanceService, MatchStreak
from smart_attendance.ui.common import center, set_icon

DISPLAY_WIDTH = 720
TICK_MS = 1  # camera.read() already waits for the next frame
GREEN, RED, WHITE = (0, 170, 0), (0, 0, 220), (255, 255, 255)


def draw_box(frame: np.ndarray, box: Box, color: tuple[int, int, int],
             label: str | None = None) -> None:
    thickness = max(2, frame.shape[1] // 400)
    cv2.rectangle(frame, (box.x, box.y), (box.x + box.w, box.y + box.h), color, thickness)
    if label:
        scale = frame.shape[1] / 1100
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(frame, (box.x, box.y - th - 16), (box.x + tw + 12, box.y), color, -1)
        cv2.putText(frame, label, (box.x + 6, box.y - 9), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, WHITE, 2, cv2.LINE_AA)


class CameraDialog(tb.Toplevel):
    """Base dialog: shows the camera feed; subclasses implement `process`."""

    def __init__(self, parent: tk.Misc, title: str, camera_index: int) -> None:
        self._camera = Camera(camera_index)
        self._camera.__enter__()  # raises CameraError before any window is shown
        super().__init__(title=title, resizable=(False, False))
        self.transient(parent)
        set_icon(self)
        self.error: str | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._job: str | None = None

        body = tb.Frame(self, padding=16)
        body.pack(fill="both", expand=True)
        self.title_label = tb.Label(body, text="", font=("Segoe UI", 14, "bold"))
        self.title_label.pack(anchor="w")
        self.status_label = tb.Label(body, text="", font=("Segoe UI", 10))
        self.status_label.pack(anchor="w", pady=(2, 8))
        self.video = tb.Label(body)
        self.video.pack()
        self.progress = tb.Progressbar(body, maximum=1, value=0)
        self.progress.pack(fill="x", pady=(10, 0))
        self.buttons = tb.Frame(body)
        self.buttons.pack(fill="x", pady=(10, 0))
        tb.Button(self.buttons, text="Batal (Esc)", bootstyle="secondary",
                  command=self.cancel).pack(side="right")

        self.bind("<Escape>", lambda _e: self.cancel())
        self.protocol("WM_DELETE_WINDOW", self.cancel)

    # Subclass hooks -------------------------------------------------------

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Handle one camera frame and return the image to show."""
        raise NotImplementedError

    def cancel(self) -> None:
        self.close()

    # Loop -----------------------------------------------------------------

    def run(self) -> None:
        """Show the dialog modally until it is closed."""
        center(self)
        self.grab_set()
        self.focus_set()
        self._tick()
        self.wait_window()

    def _tick(self) -> None:
        try:
            frame = self._camera.read()
        except CameraError as e:
            self.error = str(e)
            self.close()
            return
        shown = self.process(frame)
        if not self.winfo_exists():  # process() may have closed the dialog
            return
        self._show(shown)
        self._job = self.after(TICK_MS, self._tick)

    def _show(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        size = (DISPLAY_WIDTH, round(h * DISPLAY_WIDTH / w))
        small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        self.video.configure(image=self._photo)

    def close(self) -> None:
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        self._camera.__exit__(None, None, None)
        if self.winfo_exists():
            self.grab_release()
            self.destroy()


class EnrollmentCamera(CameraDialog):
    """Take `per_pose` photos for each pose. `faces` is None if cancelled."""

    def __init__(self, parent: tk.Misc, camera_index: int, detector: FaceDetector,
                 poses: tuple[str, ...], per_pose: int) -> None:
        super().__init__(parent, "Rekam Wajah", camera_index)
        self.detector = detector
        self.poses = poses
        self.per_pose = per_pose
        self.faces: list[np.ndarray] | None = []
        self._pending: tuple[np.ndarray, Box] | None = None
        self.progress.configure(maximum=len(poses) * per_pose)

        self.capture_button = tb.Button(self.buttons, text="Ambil Foto (Enter)",
                                        command=self.capture, state="disabled")
        self.capture_button.pack(side="left")
        self.bind("<Return>", lambda _e: self.capture())
        self.bind("<space>", lambda _e: self.capture())

    @property
    def _pose_index(self) -> int:
        return len(self.faces) // self.per_pose

    def process(self, frame: np.ndarray) -> np.ndarray:
        boxes = self.detector.detect(frame)
        one_face = len(boxes) == 1
        self._pending = (frame, boxes[0]) if one_face else None
        shown = frame.copy()
        for box in boxes:
            draw_box(shown, box, GREEN if one_face else RED)

        pose = self.poses[self._pose_index]
        taken = len(self.faces) % self.per_pose
        self.title_label.configure(
            text=f"Pose {self._pose_index + 1}/{len(self.poses)}: {pose}  ·  "
                 f"foto {taken}/{self.per_pose}")
        self.status_label.configure(
            text="Siap. Tekan Enter atau Spasi untuk mengambil foto." if one_face else
            "Wajah tidak terdeteksi. Hadapkan wajah ke kamera." if not boxes else
            "Terdeteksi lebih dari satu wajah. Pastikan hanya satu orang di depan kamera.")
        self.capture_button.configure(state="normal" if one_face else "disabled")
        return shown

    def capture(self) -> None:
        if self._pending is None:
            return
        frame, box = self._pending
        self._pending = None
        self.faces.append(crop_face(frame, box))
        self.progress.configure(value=len(self.faces))
        if len(self.faces) >= len(self.poses) * self.per_pose:
            self.close()

    def cancel(self) -> None:
        self.faces = None
        self.close()


class VerificationCamera(CameraDialog):
    """Watch until the face matches `required` frames in a row.

    `result` is True on success, False on timeout and None if cancelled.
    """

    def __init__(self, parent: tk.Misc, camera_index: int, detector: FaceDetector,
                 service: AttendanceService, nobp: str, required: int,
                 timeout: float) -> None:
        super().__init__(parent, "Verifikasi Wajah", camera_index)
        self.detector = detector
        self.service = service
        self.nobp = nobp
        self.streak = MatchStreak(required)
        self.deadline = time.monotonic() + timeout
        self.result: bool | None = None
        self.progress.configure(maximum=required)
        self.title_label.configure(text=f"Verifikasi NoBP {nobp}")

    def process(self, frame: np.ndarray) -> np.ndarray:
        shown = frame.copy()
        boxes = self.detector.detect(frame)
        if boxes:
            box = max(boxes, key=lambda b: b.w * b.h)  # the face closest to the camera
            matched, dist = self.service.compare(self.nobp, crop_face(frame, box))
            self.streak.update(matched)
            draw_box(shown, box, GREEN if matched else RED,
                     f"Cocok ({dist:.2f})" if matched else f"Tidak cocok ({dist:.2f})")
        self.progress.configure(value=self.streak.count)

        remaining = self.deadline - time.monotonic()
        if self.streak.done:
            self.result = True
            self.status_label.configure(text="Wajah cocok.")
            self.after(500, self.close)  # keep the green box visible briefly
            return shown
        if remaining <= 0:
            self.result = False
            self.close()
            return shown
        self.status_label.configure(
            text=f"Tatap kamera. Sisa waktu {remaining:.0f} detik." if boxes else
            f"Wajah tidak terdeteksi. Sisa waktu {remaining:.0f} detik.")
        return shown

    def _tick(self) -> None:
        if self.result is True:  # finished; waiting for the delayed close
            return
        super()._tick()
