import numpy as np
import pytest

from smart_attendance.face.matcher import distance, is_match, l2_normalize, mean_embedding


def test_l2_normalize_unit_length():
    v = l2_normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), [1.0, 1.0], rtol=1e-6)


def test_mean_embedding_uses_all_vectors():
    # The old app kept only the last photo; the signature must reflect every photo.
    sig = mean_embedding(np.array([[1.0, 0.0], [0.0, 1.0]]))
    np.testing.assert_allclose(sig, [np.sqrt(0.5), np.sqrt(0.5)], rtol=1e-6)


def test_mean_embedding_rejects_empty():
    with pytest.raises(ValueError):
        mean_embedding(np.empty((0, 4)))


def test_is_match_threshold():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert distance(a, a) == 0
    assert is_match(a, a, 0.5)
    assert not is_match(a, b, 0.5)  # distance sqrt(2)
