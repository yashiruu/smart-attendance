"""OpenCV preview windows for enrollment and verification.

These still use cv2.imshow; showing the video inside the Tk window is planned.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from smart_attendance.camera import Camera
from smart_attendance.face.detector import Box, FaceDetector, crop_face
from smart_attendance.services.attendance import AttendanceService, MatchStreak

KEY_ENTER, KEY_ESC = 13, 27
GREEN, RED, WHITE = (0, 170, 0), (0, 0, 220), (255, 255, 255)


def _draw_box(frame: np.ndarray, box: Box, color: tuple[int, int, int],
              label: str | None = None) -> None:
    cv2.rectangle(frame, (box.x, box.y), (box.x + box.w, box.y + box.h), color, 2)
    if label:
        cv2.rectangle(frame, (box.x, box.y - 28), (box.x + box.w, box.y), color, -1)
        cv2.putText(frame, label, (box.x + 4, box.y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, WHITE, 1, cv2.LINE_AA)


def _draw_banner(frame: np.ndarray, lines: list[str]) -> None:
    height = 12 + 26 * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, WHITE, 1, cv2.LINE_AA)


def _window_closed(name: str) -> bool:
    return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1


def capture_enrollment_faces(camera_index: int, detector: FaceDetector,
                             poses: tuple[str, ...], per_pose: int) -> list[np.ndarray] | None:
    """Let the user take `per_pose` photos for each pose. None if cancelled.

    A photo is only taken when exactly one face is visible.
    """
    window = "Rekam Wajah"
    faces: list[np.ndarray] = []
    try:
        with Camera(camera_index) as cam:
            cv2.namedWindow(window)
            for pose in poses:
                taken = 0
                while taken < per_pose:
                    frame = cam.read()
                    boxes = detector.detect(frame)
                    display = frame.copy()
                    one_face = len(boxes) == 1
                    for box in boxes:
                        _draw_box(display, box, GREEN if one_face else RED)
                    status = ("Enter: ambil foto" if one_face else
                              "Wajah tidak terdeteksi" if not boxes else
                              "Pastikan hanya satu wajah")
                    _draw_banner(display, [f"Pose {pose}: {taken}/{per_pose}",
                                           f"{status}   |   Esc: batal"])
                    cv2.imshow(window, display)

                    key = cv2.waitKey(1) & 0xFF
                    if key == KEY_ESC or _window_closed(window):
                        return None
                    if key == KEY_ENTER and one_face:
                        faces.append(crop_face(frame, boxes[0]))
                        taken += 1
        return faces
    finally:
        cv2.destroyAllWindows()


def verify_face(camera_index: int, detector: FaceDetector, service: AttendanceService,
                nobp: str, required: int, timeout: float) -> bool | None:
    """Watch the camera until the face matches `required` frames in a row.

    Returns True on success, False on timeout, None if the user cancelled.
    """
    window = "Verifikasi Wajah"
    streak = MatchStreak(required)
    deadline = time.monotonic() + timeout
    try:
        with Camera(camera_index) as cam:
            cv2.namedWindow(window)
            while True:
                frame = cam.read()
                boxes = detector.detect(frame)
                display = frame.copy()
                if boxes:
                    box = max(boxes, key=lambda b: b.w * b.h)  # closest face
                    matched, dist = service.compare(nobp, crop_face(frame, box))
                    streak.update(matched)
                    label = f"{nobp} ({dist:.2f})" if matched else f"Tidak cocok ({dist:.2f})"
                    _draw_box(display, box, GREEN if matched else RED, label)

                remaining = max(0.0, deadline - time.monotonic())
                _draw_banner(display, [f"Verifikasi {streak.count}/{required}",
                                       f"Sisa waktu {remaining:.0f} s   |   Esc: batal"])
                cv2.imshow(window, display)

                key = cv2.waitKey(1) & 0xFF
                if key == KEY_ESC or _window_closed(window):
                    return None
                if streak.done:
                    cv2.waitKey(400)  # let the user see the green box
                    return True
                if remaining <= 0:
                    return False
    finally:
        cv2.destroyAllWindows()
