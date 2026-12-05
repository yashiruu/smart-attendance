from smart_attendance.auth import hash_password, verify_password


def test_hash_roundtrip():
    stored = hash_password("rahasia")
    assert "rahasia" not in stored
    assert verify_password("rahasia", stored)
    assert not verify_password("salah", stored)


def test_same_password_gets_different_salt():
    assert hash_password("12345") != hash_password("12345")


def test_malformed_hash_is_rejected():
    assert not verify_password("12345", "12345")
    assert not verify_password("12345", "md5$1$00$00")
