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
                 min_size: int = 80) -> None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = (min_size, min_size)

    def detect(self, frame_bgr: np.ndarray) -> list[Box]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        found = self._cascade.detectMultiScale(
            gray, self.scale_factor, self.min_neighbors, minSize=self.min_size
        )
        return [Box(int(x), int(y), int(w), int(h)) for x, y, w, h in found]


def crop_face(frame_bgr: np.ndarray, box: Box) -> np.ndarray:
    """Return the face region as an RGB image."""
    height, width = frame_bgr.shape[:2]
    x1, y1 = max(box.x, 0), max(box.y, 0)
    x2, y2 = min(box.x + box.w, width), min(box.y + box.h, height)
    return cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
