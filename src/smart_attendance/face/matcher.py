"""Comparing face embeddings."""

from __future__ import annotations

import numpy as np


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Scale vectors (last axis) to unit length."""
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, 1e-12)


def mean_embedding(embeddings: np.ndarray) -> np.ndarray:
    """Combine several embeddings of one person into a single signature."""
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("expected a non-empty 2-D array of embeddings")
    return l2_normalize(l2_normalize(embeddings).mean(axis=0))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def is_match(a: np.ndarray, b: np.ndarray, threshold: float) -> bool:
    return distance(a, b) <= threshold
