"""File-based storage: JSON for records, NPZ for face embeddings.

Layout inside the data folder::

    students.json     {"<nobp>": {"name", "password_hash", "enrolled_on"}}
    attendance.json   {"<YYYY-MM-DD>": {"<nobp>": "<HH:MM:SS>"}}
    embeddings.npz    one normalised embedding per NoBP
    faces/<nobp>/     enrollment photos

Every write goes to a temporary file first and is then swapped in with
os.replace, so a crash never leaves a half-written file behind.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from smart_attendance.models import AttendanceRecord, Student


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True)
    _atomic_write_bytes(path, text.encode("utf-8"))


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as f:
        return json.load(f)


class JsonStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.students_path = self.data_dir / "students.json"
        self.attendance_path = self.data_dir / "attendance.json"
        self.embeddings_path = self.data_dir / "embeddings.npz"
        self.faces_root = self.data_dir / "faces"

    # Students -------------------------------------------------------------

    def load_students(self) -> dict[str, Student]:
        raw = read_json(self.students_path, {})
        return {nobp: Student(nobp=nobp, **fields) for nobp, fields in raw.items()}

    def save_student(self, student: Student) -> None:
        raw = read_json(self.students_path, {})
        raw[student.nobp] = {
            "name": student.name,
            "password_hash": student.password_hash,
            "enrolled_on": student.enrolled_on,
        }
        atomic_write_json(self.students_path, raw)

    # Embeddings -----------------------------------------------------------

    def load_embeddings(self) -> dict[str, np.ndarray]:
        if not self.embeddings_path.exists():
            return {}
        with np.load(self.embeddings_path) as npz:
            return {key: npz[key] for key in npz.files}

    def save_embedding(self, nobp: str, embedding: np.ndarray) -> None:
        embeddings = self.load_embeddings()
        embeddings[nobp] = np.asarray(embedding, dtype=np.float32)
        tmp = self.embeddings_path.with_name(self.embeddings_path.name + ".tmp")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as f:
            np.savez(f, **embeddings)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.embeddings_path)

    # Attendance -----------------------------------------------------------

    def load_attendance(self, date: str) -> dict[str, AttendanceRecord]:
        day = read_json(self.attendance_path, {}).get(date, {})
        return {
            nobp: AttendanceRecord(nobp=nobp, date=date, time=time)
            for nobp, time in day.items()
        }

    def add_attendance(self, record: AttendanceRecord) -> bool:
        """Store a record. Returns False if the student was already present that day."""
        raw = read_json(self.attendance_path, {})
        day = raw.setdefault(record.date, {})
        if record.nobp in day:
            return False
        day[record.nobp] = record.time
        atomic_write_json(self.attendance_path, raw)
        return True

    def attendance_dates(self) -> list[str]:
        return sorted(read_json(self.attendance_path, {}))

    # Photos ---------------------------------------------------------------

    def faces_dir(self, nobp: str) -> Path:
        return self.faces_root / nobp
