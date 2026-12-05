"""Webcam access and discovery."""

from __future__ import annotations

import sys
from dataclasses import dataclass

import cv2
import numpy as np

# On Windows, Media Foundation gives ~30 fps where DirectShow gave ~8 fps.
BACKEND = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY
MAX_CAMERAS = 5  # indices probed by list_cameras()


class CameraError(RuntimeError):
    pass


@dataclass(frozen=True)
class CameraInfo:
    index: int
    width: int
    height: int

    @property
    def label(self) -> str:
        return f"Camera {self.index} ({self.width}×{self.height})"


def list_cameras(max_index: int = MAX_CAMERAS) -> list[CameraInfo]:
    """Try camera indices 0..max_index-1 and return those that deliver a frame.

    OpenCV has no portable way to get device names, so cameras are identified
    by index and resolution. Each working camera takes well under a second.
    """
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, BACKEND)
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if ok and frame is not None:
                height, width = frame.shape[:2]
                found.append(CameraInfo(index, width, height))
        finally:
            cap.release()
    return found


class Camera:
    """Context manager around cv2.VideoCapture that fails loudly."""

    def __init__(self, index: int = 0) -> None:
        self.index = index
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> Camera:
        self._cap = cv2.VideoCapture(self.index, BACKEND)
        if not self._cap.isOpened():
            self._cap.release()
            raise CameraError(
                f"Camera {self.index} could not be opened. "
                "Pick another camera in the main window, or check that no other app is using it."
            )
        return self

    def read(self) -> np.ndarray:
        assert self._cap is not None, "use Camera inside a with-block"
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError("Could not read an image from the camera.")
        return frame

    def __exit__(self, *exc: object) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
