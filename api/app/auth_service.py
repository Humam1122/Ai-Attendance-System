from __future__ import annotations

from datetime import datetime, timezone

from .errors import InvalidCredentials, ValidationError
from .security import hash_password, normalize_email, verify_password


class AuthService:
    def __init__(self, db) -> None:
        self.db = db

    def register_student(self, name: str, email: str, password: str, consent: bool) -> dict:
        name = (name or "").strip()
        if not name:
            raise ValidationError("Name is required.")
        if not consent:
            raise ValidationError("Student consent is required before registration.")
        email = normalize_email(email)
        existing = self.db.select(
            "students", email=f"eq.{email}", select="id", limit="1"
        )
        if existing:
            raise ValidationError("That student email is already registered.")
        row = {
            "name": name,
            "email": email,
            "password_hash": hash_password(password),
            "consent_at": datetime.now(timezone.utc).isoformat(),
        }
        return self.db.insert("students", row)[0]

    def create_teacher(self, name: str, email: str, password: str) -> dict:
        name = (name or "").strip()
        if not name:
            raise ValidationError("Name is required.")
        email = normalize_email(email)
        existing = self.db.select(
            "teachers", email=f"eq.{email}", select="id", limit="1"
        )
        if existing:
            raise ValidationError("That teacher email is already registered.")
        row = {
            "name": name,
            "email": email,
            "password_hash": hash_password(password),
        }
        return self.db.insert("teachers", row)[0]

    def login(self, role: str, email: str, password: str) -> dict:
        if role not in {"teacher", "student"}:
            raise ValidationError("Choose teacher or student login.")
        email = normalize_email(email)
        table = "teachers" if role == "teacher" else "students"
        rows = self.db.select(table, email=f"eq.{email}", limit="1")
        if not rows or not verify_password(password, rows[0].get("password_hash", "")):
            raise InvalidCredentials("Invalid email or password.")
        user = rows[0]
        user["role"] = role
        return user
