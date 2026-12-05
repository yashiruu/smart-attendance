"""Checking a face against a student's signature and recording attendance."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Protocol

import numpy as np

from smart_attendance.auth import verify_password
from smart_attendance.face.matcher import distance
from smart_attendance.models import AttendanceRecord
from smart_attendance.storage import JsonStore

log = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed(self, face_rgb: np.ndarray) -> np.ndarray: ...


class MatchStreak:
    """Counts matching frames in a row; one non-matching frame resets it.

    Requiring several consecutive matches stops a single lucky frame from
    being accepted.
    """

    def __init__(self, required: int) -> None:
        self.required = required
        self.count = 0

    def update(self, matched: bool) -> bool:
        self.count = self.count + 1 if matched else 0
        return self.done

    @property
    def done(self) -> bool:
        return self.count >= self.required


class AttendanceService:
    def __init__(self, store: JsonStore, embedder: Embedder, threshold: float) -> None:
        self.store = store
        self.embedder = embedder
        self.threshold = threshold
        self._signatures = store.load_embeddings()

    def reload(self) -> None:
        self._signatures = self.store.load_embeddings()

    def has_signature(self, nobp: str) -> bool:
        return nobp in self._signatures

    def compare(self, nobp: str, face_rgb: np.ndarray) -> tuple[bool, float]:
        """Return (is_match, distance) between a face and the student's signature."""
        dist = distance(self.embedder.embed(face_rgb), self._signatures[nobp])
        return dist <= self.threshold, dist

    def check_password(self, nobp: str, password: str) -> bool:
        student = self.store.load_students().get(nobp)
        return student is not None and verify_password(password, student.password_hash)

    def record(self, nobp: str, now: datetime | None = None) -> tuple[AttendanceRecord, bool]:
        """Record attendance for today. Returns (record, newly_recorded)."""
        now = now or datetime.now()
        record = AttendanceRecord(nobp=nobp, date=now.date().isoformat(),
                                  time=now.strftime("%H:%M:%S"))
        added = self.store.add_attendance(record)
        log.info("Attendance %s %s (%s)", nobp, record.date,
                 "recorded" if added else "already present")
        return record, added
