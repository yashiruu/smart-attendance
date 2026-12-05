"""Plain data objects shared by the storage, service and UI layers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Student:
    nobp: str
    name: str
    password_hash: str
    enrolled_on: str  # ISO date, e.g. "2023-01-28"


@dataclass(frozen=True)
class AttendanceRecord:
    nobp: str
    date: str  # ISO date, "2023-01-28"
    time: str  # "15:05:09"


@dataclass(frozen=True)
class ReportRow:
    no: int
    nobp: str
    name: str
    date: str
    time: str | None  # None when absent

    @property
    def present(self) -> bool:
        return self.time is not None

    @property
    def status(self) -> str:
        return "Hadir" if self.present else "Tidak Hadir"
