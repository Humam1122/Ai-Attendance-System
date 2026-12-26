from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from .errors import InvalidCredentials, ValidationError

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not EMAIL_PATTERN.fullmatch(email):
        raise ValidationError("Enter a valid email address.")
    return email


def validate_password(password: str) -> None:
    if len(password or "") < 8:
        raise ValidationError("Password must be at least 8 characters.")


def hash_password(password: str) -> str:
    validate_password(password)
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, AttributeError):
        return False


def _check_secret(secret: str) -> None:
    if not secret or "replace_with" in secret or "your_" in secret:
        raise RuntimeError("Set JWT_SECRET in api/.env before signing in.")
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError("JWT_SECRET must be at least 32 bytes long.")


def create_token(user: dict, role: str, secret: str) -> str:
    _check_secret(secret)
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user["id"]),
        "role": role,
        "email": user["email"],
        "name": user["name"],
        "iat": now,
        "exp": now + timedelta(hours=12),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def decode_token(token: str, secret: str) -> dict:
    _check_secret(secret)
    try:
        return jwt.decode(token, secret, algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise InvalidCredentials("Invalid or expired login token.") from exc
