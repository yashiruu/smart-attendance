import numpy as np
import pytest

from smart_attendance.evaluation import (
    equal_error,
    evaluate,
    pair_distances,
    rank1_accuracy,
    rates,
    zero_far_threshold,
)

SIGS = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}
PROBES = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
LABELS = ["a", "a", "b"]  # second probe is closer to "b": a misidentified face


def test_pair_distances_split():
    genuine, impostor = pair_distances(PROBES, LABELS, SIGS)
    assert genuine.size == 3 and impostor.size == 3
    assert genuine.min() == 0


def test_rank1_accuracy():
    assert rank1_accuracy(PROBES, LABELS, SIGS) == pytest.approx(2 / 3)


def test_rates():
    genuine, impostor = np.array([0.1, 0.5]), np.array([0.4, 1.0])
    p = rates(genuine, impostor, 0.45)
    assert (p.far, p.frr) == (0.5, 0.5)


def test_equal_error_on_separable_data_is_zero():
    eer, point = equal_error(np.array([0.1, 0.2]), np.array([0.8, 0.9]))
    assert eer == 0
    assert 0.2 <= point.threshold < 0.8


def test_zero_far_threshold_sits_between_classes():
    p = zero_far_threshold(np.array([0.1, 0.3, 0.9]), np.array([0.5, 1.2]))
    assert p.threshold == pytest.approx(0.4)
    assert p.far == 0
    assert p.frr == pytest.approx(1 / 3)


def test_evaluate_report():
    report = evaluate(PROBES, LABELS, SIGS, configured_threshold=0.5)
    assert report.genuine_pairs == 3 and report.impostor_pairs == 3
    assert report.configured_point.threshold == 0.5
    assert set(report.to_dict()) >= {"eer", "rank1_accuracy", "zero_far_point"}
