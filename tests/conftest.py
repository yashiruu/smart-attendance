from __future__ import annotations

import numpy as np
import pytest

from smart_attendance.storage import JsonStore


@pytest.fixture
def store(tmp_path) -> JsonStore:
    return JsonStore(tmp_path / "data")


class FakeEmbedder:
    """Maps an image to a fixed vector based on its mean pixel value."""

    def embed(self, face_rgb: np.ndarray) -> np.ndarray:
        return self.embed_many([face_rgb])[0]

    def embed_many(self, faces_rgb: list[np.ndarray]) -> np.ndarray:
        out = []
        for face in faces_rgb:
            v = np.zeros(4, np.float32)
            v[int(face.mean()) % 4] = 1.0
            out.append(v)
        return np.stack(out)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


def face(value: int) -> np.ndarray:
    return np.full((20, 20, 3), value, dtype=np.uint8)
