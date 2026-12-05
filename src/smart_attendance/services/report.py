"""Daily attendance summary and CSV export."""

from __future__ import annotations

import csv
from pathlib import Path

from smart_attendance.models import ReportRow
from smart_attendance.storage import JsonStore


def daily_report(store: JsonStore, date: str) -> list[ReportRow]:
    """One row per student enrolled on or before `date` (ISO), present or not."""
    attendance = store.load_attendance(date)
    students = sorted(
        (s for s in store.load_students().values() if s.enrolled_on <= date),
        key=lambda s: s.nobp,
    )
    return [
        ReportRow(
            no=i,
            nobp=s.nobp,
            name=s.name,
            date=date,
            time=attendance[s.nobp].time if s.nobp in attendance else None,
        )
        for i, s in enumerate(students, start=1)
    ]


def export_csv(rows: list[ReportRow], path: Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["No", "NoBP", "Nama", "Tanggal", "Jam", "Keterangan"])
        for r in rows:
            writer.writerow([r.no, r.nobp, r.name, r.date, r.time or "-", r.status])
