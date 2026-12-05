"""Webcam access."""

from __future__ import annotations

import sys

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class Camera:
    """Context manager around cv2.VideoCapture that fails loudly."""

    def __init__(self, index: int = 0) -> None:
        self.index = index
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> Camera:
        # On Windows, Media Foundation gives ~30 fps where DirectShow gave ~8 fps.
        backend = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(self.index, backend)
        if not self._cap.isOpened():
            self._cap.release()
            raise CameraError(
                f"Kamera dengan indeks {self.index} tidak dapat dibuka. "
                "Periksa [camera] index di config.toml."
            )
        return self

    def read(self) -> np.ndarray:
        assert self._cap is not None, "use Camera inside a with-block"
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError("Gagal membaca gambar dari kamera.")
        return frame

    def __exit__(self, *exc: object) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
