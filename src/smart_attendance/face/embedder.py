"""Face embeddings from an ONNX model (FaceNet by default)."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from smart_attendance.face.matcher import l2_normalize

log = logging.getLogger(__name__)

INPUT_SIZE = 160
_GPU_PROVIDERS = ("DmlExecutionProvider", "CUDAExecutionProvider")


def preprocess(face_rgb: np.ndarray) -> np.ndarray:
    """Resize to 160x160 and standardise per image, as the FaceNet model expects."""
    face = cv2.resize(face_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    face = face.astype(np.float32)
    return (face - face.mean()) / max(float(face.std()), 1e-6)


class FaceEmbedder:
    def __init__(self, model_path: Path, use_gpu: bool = True) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. See README for how to create it "
                "with scripts/convert_facenet.py."
            )
        available = ort.get_available_providers()
        providers = [p for p in _GPU_PROVIDERS if use_gpu and p in available]
        providers.append("CPUExecutionProvider")
        self._session = ort.InferenceSession(str(model_path), providers=providers)
        self._input = self._session.get_inputs()[0].name
        active = self._session.get_providers()[0]
        self.device = "CPU" if active == "CPUExecutionProvider" else f"GPU ({active})"
        log.info("Loaded %s on %s", Path(model_path).name, self.device)
        # The first run is slow (graph setup); do it now instead of during capture.
        self._run(np.zeros((1, INPUT_SIZE, INPUT_SIZE, 3), np.float32))

    def _run(self, batch: np.ndarray) -> np.ndarray:
        return self._session.run(None, {self._input: batch})[0]

    def embed(self, face_rgb: np.ndarray) -> np.ndarray:
        return self.embed_many([face_rgb])[0]

    def embed_many(self, faces_rgb: list[np.ndarray], normalize: bool = True) -> np.ndarray:
        """Embed a list of faces. `normalize=False` returns raw model output
        (only needed to reproduce the old thesis behaviour in evaluation)."""
        batch = np.stack([preprocess(face) for face in faces_rgb])
        out = self._run(batch)
        return l2_normalize(out) if normalize else out
