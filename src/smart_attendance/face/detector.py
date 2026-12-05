"""Face detection with OpenCV's Haar cascade."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np


class Box(NamedTuple):
    x: int
    y: int
    w: int
    h: int


class FaceDetector:
    def __init__(self, scale_factor: float = 1.3, min_neighbors: int = 5,
                 min_size: int = 60, max_width: int = 640) -> None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = (min_size, min_size)
        self.max_width = max_width

    def detect(self, frame_bgr: np.ndarray) -> list[Box]:
        """Find faces. Large frames are searched at `max_width` for speed and
        the boxes are scaled back to the original size."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, self.max_width / gray.shape[1])
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        found = self._cascade.detectMultiScale(
            gray, self.scale_factor, self.min_neighbors, minSize=self.min_size
        )
        return [Box(*(round(v / scale) for v in box)) for box in found]


def crop_face(frame_bgr: np.ndarray, box: Box) -> np.ndarray:
    """Return the face region as an RGB image."""
    height, width = frame_bgr.shape[:2]
    x1, y1 = max(box.x, 0), max(box.y, 0)
    x2, y2 = min(box.x + box.w, width), min(box.y + box.h, height)
    return cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
