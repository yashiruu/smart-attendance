"""Verification metrics for choosing and reporting the match threshold.

Terms
-----
genuine pair   probe and signature belong to the same person
impostor pair  probe and signature belong to different people
FAR  False Accept Rate: share of impostor pairs accepted (distance <= threshold)
FRR  False Reject Rate: share of genuine pairs rejected (distance > threshold)
EER  Equal Error Rate: the point where FAR and FRR are equal
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class OperatingPoint:
    threshold: float
    far: float
    frr: float


@dataclass(frozen=True)
class Report:
    genuine_pairs: int
    impostor_pairs: int
    rank1_accuracy: float
    eer: float
    eer_point: OperatingPoint
    zero_far_point: OperatingPoint  # loosest threshold that accepts no impostor
    configured_point: OperatingPoint

    def to_dict(self) -> dict:
        return asdict(self)


def pair_distances(probes: np.ndarray, probe_labels: list[str],
                   signatures: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Distances of every probe to every signature, split into genuine and impostor."""
    names = list(signatures)
    gallery = np.stack([signatures[n] for n in names])
    dist = np.linalg.norm(probes[:, None, :] - gallery[None, :, :], axis=-1)
    same = np.array(probe_labels)[:, None] == np.array(names)[None, :]
    return dist[same], dist[~same]


def rank1_accuracy(probes: np.ndarray, probe_labels: list[str],
                   signatures: dict[str, np.ndarray]) -> float:
    """Share of probes whose nearest signature is their own."""
    names = list(signatures)
    gallery = np.stack([signatures[n] for n in names])
    dist = np.linalg.norm(probes[:, None, :] - gallery[None, :, :], axis=-1)
    predicted = np.array(names)[dist.argmin(axis=1)]
    return float((predicted == np.array(probe_labels)).mean())


def rates(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> OperatingPoint:
    return OperatingPoint(
        threshold=float(threshold),
        far=float((impostor <= threshold).mean()),
        frr=float((genuine > threshold).mean()),
    )


def curve(genuine: np.ndarray, impostor: np.ndarray,
          thresholds: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FAR and FRR for each threshold (default: every observed distance)."""
    if thresholds is None:
        thresholds = np.unique(np.concatenate([genuine, impostor]))
    far = (impostor[None, :] <= thresholds[:, None]).mean(axis=1)
    frr = (genuine[None, :] > thresholds[:, None]).mean(axis=1)
    return thresholds, far, frr


def equal_error(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, OperatingPoint]:
    thresholds, far, frr = curve(genuine, impostor)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), OperatingPoint(float(thresholds[i]),
                                                        float(far[i]), float(frr[i]))


def zero_far_threshold(genuine: np.ndarray, impostor: np.ndarray) -> OperatingPoint:
    """Loosest threshold below the closest impostor: halfway to it from the
    largest genuine distance underneath, so FAR = 0 with the lowest FRR."""
    closest_impostor = float(impostor.min())
    below = genuine[genuine < closest_impostor]
    threshold = (float(below.max()) + closest_impostor) / 2 if below.size else closest_impostor / 2
    return rates(genuine, impostor, threshold)


def evaluate(probes: np.ndarray, probe_labels: list[str], signatures: dict[str, np.ndarray],
             configured_threshold: float) -> Report:
    genuine, impostor = pair_distances(probes, probe_labels, signatures)
    eer, eer_point = equal_error(genuine, impostor)
    return Report(
        genuine_pairs=int(genuine.size),
        impostor_pairs=int(impostor.size),
        rank1_accuracy=rank1_accuracy(probes, probe_labels, signatures),
        eer=eer,
        eer_point=eer_point,
        zero_far_point=zero_far_threshold(genuine, impostor),
        configured_point=rates(genuine, impostor, configured_threshold),
    )
