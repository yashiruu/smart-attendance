"""Daily attendance summary and CSV export."""

from __future__ import annotations

import csv
from pathlib import Path

from smart_attendance.models import ReportRow, StudentSummary
from smart_attendance.storage import JsonStore

# An "attendance day" is any date on which at least one student was recorded.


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


def student_summaries(store: JsonStore) -> list[StudentSummary]:
    """Every enrolled student with photo count and attendance totals."""
    dates = store.attendance_dates()
    present: dict[str, int] = {}
    for day in dates:
        for nobp in store.load_attendance(day):
            present[nobp] = present.get(nobp, 0) + 1
    return [
        StudentSummary(
            nobp=s.nobp,
            name=s.name,
            enrolled_on=s.enrolled_on,
            photos=len(list(store.faces_dir(s.nobp).glob("*.jpg"))),
            present_days=present.get(s.nobp, 0),
            total_days=sum(day >= s.enrolled_on for day in dates),
        )
        for s in sorted(store.load_students().values(), key=lambda s: s.nobp)
    ]


def student_history(store: JsonStore, nobp: str) -> list[ReportRow]:
    """One row per attendance day since the student enrolled, newest first."""
    student = store.load_students()[nobp]
    days = [d for d in reversed(store.attendance_dates()) if d >= student.enrolled_on]
    rows = []
    for i, day in enumerate(days, start=1):
        record = store.load_attendance(day).get(nobp)
        rows.append(ReportRow(no=i, nobp=nobp, name=student.name, date=day,
                              time=record.time if record else None))
    return rows


def export_csv(rows: list[ReportRow], path: Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["No", "Student ID", "Name", "Date", "Time", "Status"])
        for r in rows:
            writer.writerow([r.no, r.nobp, r.name, r.date, r.time or "-", r.status])
