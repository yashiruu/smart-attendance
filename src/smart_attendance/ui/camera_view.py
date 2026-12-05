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
from smart_attendance.face.embedder import FaceEmbedder
from smart_attendance.services.attendance import AttendanceService, MatchStreak
from smart_attendance.ui.common import center, set_icon

DISPLAY_WIDTH = 720
TICK_MS = 1  # camera.read() already waits for the next frame
GREEN, RED, GREY = (0, 200, 0), (0, 0, 220), (150, 150, 150)
BLACK, WHITE = (0, 0, 0), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Label size follows the face size: bigger (closer) faces get bigger text.
# Tuned on 640 px wide frames; scaled for other frame widths.
FONT_PER_FACE_PX = 0.002
FONT_MIN, FONT_MAX = 0.4, 0.8
REFERENCE_WIDTH = 640


def label_font_scale(face_width: int, frame_width: int) -> float:
    """Font scale for a face label, proportional to the face width and clamped."""
    k = frame_width / REFERENCE_WIDTH
    scale = (face_width / k) * FONT_PER_FACE_PX
    return round(max(FONT_MIN, min(FONT_MAX, scale)) * k, 2)


def draw_box(frame: np.ndarray, box: Box, color: tuple[int, int, int],
             label: str | None = None) -> None:
    """Draw a face box with an optional filled label bar sized to the face."""
    k = frame.shape[1] / REFERENCE_WIDTH
    thickness = max(1, round(k))
    cv2.rectangle(frame, (box.x, box.y), (box.x + box.w, box.y + box.h), color, thickness)
    if not label:
        return

    scale = label_font_scale(box.w, frame.shape[1])
    text_thickness = max(1, round(k))
    (tw, th), baseline = cv2.getTextSize(label, FONT, scale, text_thickness)
    pad = round(6 * k)
    bar_h = th + baseline + 2 * pad
    bar_w = max(box.w, tw + 2 * pad)
    # Put the bar above the box, or inside its top edge when there is no room above.
    top = box.y - bar_h if box.y - bar_h >= 0 else box.y
    cv2.rectangle(frame, (box.x, top), (box.x + bar_w, top + bar_h), color, -1)
    text_color = WHITE if color == RED else BLACK
    cv2.putText(frame, label, (box.x + pad, top + pad + th), FONT, scale, text_color,
                text_thickness, cv2.LINE_AA)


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
        tb.Button(self.buttons, text="Cancel (Esc)", bootstyle="secondary",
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
        super().__init__(parent, "Capture Face", camera_index)
        self.detector = detector
        self.poses = poses
        self.per_pose = per_pose
        self.faces: list[np.ndarray] | None = []
        self._pending: tuple[np.ndarray, Box] | None = None
        self.progress.configure(maximum=len(poses) * per_pose)

        self.capture_button = tb.Button(self.buttons, text="Take Photo (Enter)",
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
                 f"photo {taken}/{self.per_pose}")
        self.status_label.configure(
            text="Ready. Press Enter or Space to take a photo." if one_face else
            "No face detected. Face the camera." if not boxes else
            "More than one face detected. Make sure only one person is in front of the camera.")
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


class CameraTest(CameraDialog):
    """Developer tool: live detection and recognition with timings.

    Recognised faces are compared with all enrolled signatures; the nearest one
    is shown with its distance, green when it is within the match threshold.
    Mode "single" recognises only the largest face (as attendance does) and
    marks the others grey; mode "multi" recognises every face.
    """

    def __init__(self, parent: tk.Misc, camera_index: int, detector: FaceDetector,
                 embedder: FaceEmbedder, signatures: dict[str, np.ndarray],
                 names: dict[str, str], threshold: float, mode: str = "multi") -> None:
        super().__init__(parent, "Camera Test", camera_index)
        self.detector = detector
        self.embedder = embedder
        self.signatures = signatures
        self.names = names
        self.threshold = threshold
        self._last = time.perf_counter()
        self._fps = 0.0
        self.progress.pack_forget()
        self.title_label.configure(
            text=f"Camera Test · camera {camera_index} · {embedder.device}")

        self.mode = tk.StringVar(master=self, value=mode)
        tb.Label(self.buttons, text="Mode:").pack(side="left", padx=(0, 6))
        for value, text in (("single", "Single face"), ("multi", "All faces")):
            tb.Radiobutton(self.buttons, text=text, value=value, variable=self.mode,
                           bootstyle="toolbutton").pack(side="left")
        tb.Label(self.buttons, text="(press M to switch)",
                 font=("Segoe UI", 9)).pack(side="left", padx=8)
        self.bind("<KeyPress-m>", lambda _e: self.toggle_mode())
        self.bind("<KeyPress-M>", lambda _e: self.toggle_mode())

    def toggle_mode(self) -> None:
        self.mode.set("multi" if self.mode.get() == "single" else "single")

    def process(self, frame: np.ndarray) -> np.ndarray:
        now = time.perf_counter()
        self._fps = 0.9 * self._fps + 0.1 / max(now - self._last, 1e-6)
        self._last = now

        t0 = time.perf_counter()
        boxes = self.detector.detect(frame)
        detect_ms = 1000 * (time.perf_counter() - t0)

        shown = frame.copy()
        single = self.mode.get() == "single"
        if single and boxes:
            targets = [max(boxes, key=lambda b: b.w * b.h)]  # the face closest to the camera
            for box in boxes:
                if box is not targets[0]:
                    draw_box(shown, box, GREY)
        else:
            targets = boxes

        embed_ms = 0.0
        if targets and self.signatures:
            t0 = time.perf_counter()
            embeddings = self.embedder.embed_many([crop_face(frame, b) for b in targets])
            embed_ms = 1000 * (time.perf_counter() - t0)
            nobps = list(self.signatures)
            gallery = np.stack([self.signatures[n] for n in nobps])
            for box, emb in zip(targets, embeddings, strict=True):
                dists = np.linalg.norm(gallery - emb, axis=1)
                best = int(dists.argmin())
                matched = dists[best] <= self.threshold
                name = self.names.get(nobps[best], nobps[best]) if matched else "Unknown"
                draw_box(shown, box, GREEN if matched else RED, f"{name} ({dists[best]:.2f})")
        else:
            for box in targets:
                draw_box(shown, box, GREEN)

        h, w = frame.shape[:2]
        recognised = f"{len(targets)} recognised" if single else "all recognised"
        self.status_label.configure(
            text=f"{w}×{h} · {self._fps:.1f} fps · {len(boxes)} faces ({recognised}) · "
                 f"detect {detect_ms:.0f} ms · embedding {embed_ms:.0f} ms · "
                 f"threshold {self.threshold:.2f} · {len(self.signatures)} enrolled")
        return shown


class VerificationCamera(CameraDialog):
    """Watch until the face matches `required` frames in a row.

    `result` is True on success, False on timeout and None if cancelled.
    """

    def __init__(self, parent: tk.Misc, camera_index: int, detector: FaceDetector,
                 service: AttendanceService, nobp: str, required: int,
                 timeout: float) -> None:
        super().__init__(parent, "Face Verification", camera_index)
        self.detector = detector
        self.service = service
        self.nobp = nobp
        self.streak = MatchStreak(required)
        self.deadline = time.monotonic() + timeout
        self.result: bool | None = None
        self.progress.configure(maximum=required)
        self.title_label.configure(text=f"Verifying Student ID {nobp}")

    def process(self, frame: np.ndarray) -> np.ndarray:
        shown = frame.copy()
        boxes = self.detector.detect(frame)
        if boxes:
            box = max(boxes, key=lambda b: b.w * b.h)  # the face closest to the camera
            matched, dist = self.service.compare(self.nobp, crop_face(frame, box))
            self.streak.update(matched)
            draw_box(shown, box, GREEN if matched else RED,
                     f"Match ({dist:.2f})" if matched else f"No match ({dist:.2f})")
        self.progress.configure(value=self.streak.count)

        remaining = self.deadline - time.monotonic()
        if self.streak.done:
            self.result = True
            self.status_label.configure(text="Face matched.")
            self.after(500, self.close)  # keep the green box visible briefly
            return shown
        if remaining <= 0:
            self.result = False
            self.close()
            return shown
        self.status_label.configure(
            text=f"Look at the camera. {remaining:.0f} s left." if boxes else
            f"No face detected. {remaining:.0f} s left.")
        return shown

    def _tick(self) -> None:
        if self.result is True:  # finished; waiting for the delayed close
            return
        super()._tick()
