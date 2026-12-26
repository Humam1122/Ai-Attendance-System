import pytest

from app.auth_service import AuthService
from app.errors import InvalidCredentials, ValidationError
from app.security import create_token, decode_token, hash_password, verify_password
from conftest import FakeDB


def test_student_registration_requires_consent():
    service = AuthService(FakeDB())
    with pytest.raises(ValidationError, match="consent"):
        service.register_student("Asha", "asha@example.com", "password123", False)


def test_registration_login_and_jwt_round_trip():
    db = FakeDB()
    service = AuthService(db)
    registered = service.register_student(
        "Asha", "ASHA@example.com", "password123", True
    )
    assert registered["email"] == "asha@example.com"
    assert registered["password_hash"] != "password123"

    user = service.login("student", "asha@example.com", "password123")
    token = create_token(user, "student", "test-secret-with-at-least-32-bytes")
    payload = decode_token(token, "test-secret-with-at-least-32-bytes")
    assert payload["sub"] == str(registered["id"])
    assert payload["role"] == "student"

    with pytest.raises(InvalidCredentials):
        service.login("student", "asha@example.com", "wrong-password")


def test_password_hashing_and_validation():
    password_hash = hash_password("password123")
    assert verify_password("password123", password_hash)
    assert not verify_password("wrong", password_hash)
    with pytest.raises(ValidationError):
        hash_password("short")
