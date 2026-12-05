import numpy as np

from smart_attendance.models import AttendanceRecord, Student


def test_empty_store(store):
    assert store.load_students() == {}
    assert store.load_embeddings() == {}
    assert store.load_attendance("2023-01-28") == {}
    assert store.attendance_dates() == []


def test_students_roundtrip(store):
    s = Student("123", "Budi", "hash", "2023-01-28")
    store.save_student(s)
    assert store.load_students() == {"123": s}


def test_embeddings_roundtrip(store):
    store.save_embedding("1", np.array([1.0, 0.0]))
    store.save_embedding("2", np.array([0.0, 1.0]))
    loaded = store.load_embeddings()
    assert set(loaded) == {"1", "2"}
    np.testing.assert_array_equal(loaded["2"], [0.0, 1.0])


def test_attendance_first_record_wins(store):
    assert store.add_attendance(AttendanceRecord("1", "2023-01-28", "08:00:00"))
    assert not store.add_attendance(AttendanceRecord("1", "2023-01-28", "09:00:00"))
    assert store.load_attendance("2023-01-28")["1"].time == "08:00:00"
    assert store.attendance_dates() == ["2023-01-28"]


def test_writes_leave_no_temp_files(store):
    store.save_student(Student("1", "A", "h", "2023-01-28"))
    store.save_embedding("1", np.ones(2))
    store.add_attendance(AttendanceRecord("1", "2023-01-28", "08:00:00"))
    assert not list(store.data_dir.glob("*.tmp"))
