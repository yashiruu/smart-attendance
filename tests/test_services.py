from datetime import date, datetime

import pytest

from smart_attendance.models import AttendanceRecord
from smart_attendance.services.attendance import AttendanceService, MatchStreak
from smart_attendance.services.enrollment import EnrollmentError, EnrollmentService
from smart_attendance.services.report import (
    daily_report,
    export_csv,
    student_history,
    student_summaries,
)
from tests.conftest import face


@pytest.fixture
def enrolled(store, embedder):
    service = EnrollmentService(store, embedder)
    service.enroll("100", "Ani", "rahasia", [face(1), face(1)], today=date(2023, 1, 28))
    service.enroll("200", "Budi", "rahasia", [face(2)], today=date(2023, 1, 29))
    return store


@pytest.mark.parametrize("nobp,name,password,message", [
    ("abc", "Ani", "rahasia", "number"),
    ("100", "Ani", "rahasia", "already registered"),
    ("300", "  ", "rahasia", "Name"),
    ("300", "Cici", "123", "Password"),
])
def test_enrollment_validation(enrolled, embedder, nobp, name, password, message):
    with pytest.raises(EnrollmentError, match=message):
        EnrollmentService(enrolled, embedder).enroll(nobp, name, password, [face(3)])


def test_enrollment_saves_photos_signature_and_hashed_password(enrolled):
    student = enrolled.load_students()["100"]
    assert student.enrolled_on == "2023-01-28"
    assert student.password_hash != "rahasia"
    assert len(list(enrolled.faces_dir("100").glob("*.jpg"))) == 2
    assert set(enrolled.load_embeddings()) == {"100", "200"}


def test_attendance_compare_and_record(enrolled, embedder):
    service = AttendanceService(enrolled, embedder, threshold=0.5)
    assert service.compare("100", face(1))[0]
    assert not service.compare("100", face(2))[0]
    assert service.check_password("100", "rahasia")
    assert not service.check_password("100", "salah")
    assert not service.check_password("999", "rahasia")

    record, added = service.record("100", now=datetime(2023, 1, 29, 8, 5, 9))
    assert (record.date, record.time, added) == ("2023-01-29", "08:05:09", True)
    assert service.record("100", now=datetime(2023, 1, 29, 9, 0, 0))[1] is False


def test_match_streak_resets_on_miss():
    streak = MatchStreak(required=3)
    assert not streak.update(True)
    assert not streak.update(True)
    assert not streak.update(False)
    assert [streak.update(True) for _ in range(3)] == [False, False, True]


def test_daily_report(enrolled, tmp_path):
    enrolled.add_attendance(AttendanceRecord("200", "2023-01-29", "07:30:00"))

    rows = daily_report(enrolled, "2023-01-28")  # Budi not enrolled yet
    assert [(r.nobp, r.status) for r in rows] == [("100", "Absent")]

    rows = daily_report(enrolled, "2023-01-29")
    assert [(r.no, r.nobp, r.time, r.status) for r in rows] == [
        (1, "100", None, "Absent"),
        (2, "200", "07:30:00", "Present"),
    ]

    path = tmp_path / "out.csv"
    export_csv(rows, path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0] == "No,Student ID,Name,Date,Time,Status"
    assert lines[2] == "2,200,Budi,2023-01-29,07:30:00,Present"


def test_student_summaries_and_history(enrolled):
    enrolled.add_attendance(AttendanceRecord("100", "2023-01-28", "08:00:00"))
    enrolled.add_attendance(AttendanceRecord("200", "2023-01-29", "07:30:00"))
    enrolled.add_attendance(AttendanceRecord("100", "2023-01-30", "08:10:00"))

    summaries = {s.nobp: s for s in student_summaries(enrolled)}
    ani, budi = summaries["100"], summaries["200"]
    assert (ani.photos, ani.present_days, ani.total_days) == (2, 2, 3)
    assert (budi.photos, budi.present_days, budi.total_days) == (1, 1, 2)  # enrolled on the 29th
    assert budi.attendance_rate == 0.5

    history = student_history(enrolled, "200")
    assert [(r.date, r.status) for r in history] == [
        ("2023-01-30", "Absent"),
        ("2023-01-29", "Present"),
    ]


def test_attendance_rate_without_days(store, embedder):
    EnrollmentService(store, embedder).enroll("1", "A", "rahasia", [face(1)])
    assert student_summaries(store)[0].attendance_rate is None
