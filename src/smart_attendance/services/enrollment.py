"""Registering a student: validate input, store photos, build the face signature."""

from __future__ import annotations

import logging
from datetime import date
from typing import Protocol

import cv2
import numpy as np

from smart_attendance.auth import hash_password
from smart_attendance.face.matcher import mean_embedding
from smart_attendance.models import Student
from smart_attendance.storage import JsonStore

log = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed_many(self, faces_rgb: list[np.ndarray]) -> np.ndarray: ...


class EnrollmentError(ValueError):
    """Input that cannot be enrolled; the message is shown to the user."""


def validate_new_student(store: JsonStore, nobp: str, name: str, password: str) -> None:
    if not nobp.isdigit():
        raise EnrollmentError("Student ID must be a number.")
    if nobp in store.load_students():
        raise EnrollmentError(f"Student ID {nobp} is already registered.")
    if not name.strip():
        raise EnrollmentError("Name cannot be empty.")
    if len(password) < 4:
        raise EnrollmentError("Password must be at least 4 characters.")


class EnrollmentService:
    def __init__(self, store: JsonStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def enroll(self, nobp: str, name: str, password: str,
               faces_rgb: list[np.ndarray], today: date | None = None) -> Student:
        """Save the photos and one signature built from *all* of them."""
        nobp, name = nobp.strip(), name.strip()
        validate_new_student(self.store, nobp, name, password)
        if not faces_rgb:
            raise EnrollmentError("No face photos were captured.")

        folder = self.store.faces_dir(nobp)
        folder.mkdir(parents=True, exist_ok=True)
        for i, face in enumerate(faces_rgb):
            cv2.imwrite(str(folder / f"{i:02d}.jpg"), cv2.cvtColor(face, cv2.COLOR_RGB2BGR))

        signature = mean_embedding(self.embedder.embed_many(faces_rgb))
        self.store.save_embedding(nobp, signature)

        student = Student(
            nobp=nobp,
            name=name,
            password_hash=hash_password(password),
            enrolled_on=(today or date.today()).isoformat(),
        )
        self.store.save_student(student)
        log.info("Enrolled %s with %d photos", nobp, len(faces_rgb))
        return student
