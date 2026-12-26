from __future__ import annotations

import os
import re
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

# Ensure the project root is importable when running `streamlit run ui/app.py`.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.app.attendance_service import AttendanceService
from api.app.auth_service import AuthService
from api.app.config import Settings, get_settings
from api.app.db import SupabaseDB
from api.app.errors import AppError, InvalidCredentials, PermissionDenied
from api.app.face_matching import FaceMatcher
from api.app.live_service import LiveService
from api.app.liveness_service import LivenessService
from api.app.security import create_token, decode_token

try:
    from .api_client import ApiError
except ImportError:  # Supports: streamlit run ui/app.py
    from api_client import ApiError

_USER_CACHE_TTL = 30.0
_user_cache_lock = threading.Lock()
_user_cache: dict[tuple[str, str], tuple[float, dict]] = {}
_model_lock = threading.Lock()


def _invalidate_user_cache(role: str, user_id: str) -> None:
    with _user_cache_lock:
        _user_cache.pop((role, str(user_id)), None)


def _flatten_secrets(mapping) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in mapping.items():
        if isinstance(value, (str, int, float, bool)):
            result[str(key).strip()] = str(value).strip()
        elif hasattr(value, "items"):
            result.update(_flatten_secrets(value))
    return result


def load_secrets_into_env(st_secrets=None) -> None:
    """Copy Streamlit Secrets (top-level or nested TOML tables) into os.environ."""
    if st_secrets is None:
        return
    try:
        flat = _flatten_secrets(st_secrets)
    except Exception:
        return
    changed = False
    for key, value in flat.items():
        if value and not os.environ.get(key):
            os.environ[key] = value
            changed = True
    if changed:
        get_settings.cache_clear()


@lru_cache
def _cached_db(url: str, service_role_key: str) -> SupabaseDB:
    return SupabaseDB(url, service_role_key)


def _model_ready(path: Path) -> bool:
    return path.exists() and path.stat().st_size >= 1000


def _ensure_models(settings: Settings) -> None:
    if _model_ready(settings.yunet_model) and _model_ready(settings.sface_model):
        return
    with _model_lock:
        if _model_ready(settings.yunet_model) and _model_ready(settings.sface_model):
            return
        from scripts.download_models import MODELS, download_model

        settings.model_dir.mkdir(parents=True, exist_ok=True)
        for filename, url in MODELS.items():
            destination = settings.model_dir / filename
            if not _model_ready(destination):
                download_model(url, destination)


@lru_cache
def _cached_matcher(
    yunet_path: str,
    sface_path: str,
    present_threshold: float,
    review_threshold: float,
    max_image_bytes: int,
    match_margin: float,
    detection_max_size: int,
    yunet_score_threshold: float,
    yunet_nms_threshold: float,
    sface_batch_size: int,
    min_face_size: int,
    max_detected_faces: int,
) -> FaceMatcher:
    return FaceMatcher(
        Path(yunet_path),
        Path(sface_path),
        present_threshold=present_threshold,
        review_threshold=review_threshold,
        max_image_bytes=max_image_bytes,
        match_margin=match_margin,
        detection_max_size=detection_max_size,
        yunet_score_threshold=yunet_score_threshold,
        yunet_nms_threshold=yunet_nms_threshold,
        sface_batch_size=sface_batch_size,
        min_face_size=min_face_size,
        max_detected_faces=max_detected_faces,
    )


def _get_matcher(settings: Settings) -> FaceMatcher:
    _ensure_models(settings)
    return _cached_matcher(
        str(settings.yunet_model),
        str(settings.sface_model),
        settings.present_threshold,
        settings.review_threshold,
        settings.max_image_bytes,
        settings.match_margin,
        settings.detection_max_size,
        settings.yunet_score_threshold,
        settings.yunet_nms_threshold,
        settings.sface_batch_size,
        settings.min_face_size,
        settings.max_detected_faces,
    )


def _public_user(user: dict) -> dict:
    return {k: user[k] for k in ("id", "name", "email", "role") if k in user}


def _make_attendance_service(
    db: SupabaseDB, matcher: FaceMatcher | None, settings: Settings
) -> AttendanceService:
    return AttendanceService(
        db,
        matcher=matcher,
        temp_dir=settings.temp_dir,
        present_threshold=settings.present_threshold,
        review_threshold=settings.review_threshold,
        match_margin=settings.match_margin,
    )


def _get_current_user(token: str | None, db: SupabaseDB, settings: Settings) -> dict:
    if not token:
        raise ApiError(401, "Login token is required.")
    try:
        payload = decode_token(token, settings.jwt_secret)
    except InvalidCredentials as exc:
        raise ApiError(401, str(exc)) from exc
    role = payload.get("role")
    user_id = str(payload.get("sub") or "")
    if role not in {"teacher", "student"} or not user_id:
        raise ApiError(401, "Invalid login token.")

    cache_key = (role, user_id)
    now = time.monotonic()
    with _user_cache_lock:
        cached = _user_cache.get(cache_key)
        if cached and now - cached[0] < _USER_CACHE_TTL:
            return dict(cached[1])

    table = "teachers" if role == "teacher" else "students"
    rows = db.select(table, id=f"eq.{user_id}", limit="1")
    if not rows:
        _invalidate_user_cache(role, user_id)
        raise ApiError(401, "User no longer exists.")
    user = dict(rows[0])
    user["role"] = role
    with _user_cache_lock:
        _user_cache[cache_key] = (now, dict(user))
    return user


def _require_role(role: str, token: str | None, db: SupabaseDB, settings: Settings) -> dict:
    user = _get_current_user(token, db, settings)
    if user["role"] != role:
        raise ApiError(403, f"{role} role required.")
    return user


class LocalClient:
    """In-process replacement for ApiClient so Streamlit runs without a separate FastAPI server."""

    base_url = "local"

    def __init__(self, token: str | None = None) -> None:
        self.token = token

    def _settings_and_db(self) -> tuple[Settings, SupabaseDB]:
        settings = get_settings()
        if not settings.supabase_url or not settings.supabase_service_role_key:
            try:
                import streamlit as st

                load_secrets_into_env(st.secrets)
            except Exception:
                pass
            get_settings.cache_clear()
            settings = get_settings()
        db = _cached_db(settings.supabase_url, settings.supabase_service_role_key)
        return settings, db

    def _dispatch(self, method: str, path: str, body: dict | None = None):
        settings, db = self._settings_and_db()
        body = body or {}

        # Public auth routes
        if method == "POST" and path == "/api/auth/register":
            if body.get("role", "student") != "student":
                raise PermissionDenied("Teacher accounts are created with scripts/create_teacher.py.")
            user = AuthService(db).register_student(
                body.get("name", ""),
                body.get("email", ""),
                body.get("password", ""),
                bool(body.get("consent")),
            )
            return {"id": user["id"], "message": "Student registered with consent."}

        if method == "POST" and path == "/api/auth/login":
            user = AuthService(db).login(
                body.get("role", ""),
                body.get("email", ""),
                body.get("password", ""),
            )
            token = create_token(user, user["role"], settings.jwt_secret)
            return {"access_token": token, "token_type": "bearer", "user": _public_user(user)}

        if method == "GET" and path == "/api/auth/me":
            return _public_user(_get_current_user(self.token, db, settings))

        # Teacher routes
        if method == "POST" and path == "/api/teachers/subjects":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).create_subject(
                user, body.get("name", ""), body.get("code", "")
            )

        if method == "GET" and path == "/api/teachers/subjects":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).list_subjects(user)

        m = re.fullmatch(r"/api/teachers/subjects/([^/]+)/students", path)
        if m and method == "GET":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).list_subject_students(user, m.group(1))

        m = re.fullmatch(r"/api/teachers/subjects/([^/]+)/students/([^/]+)", path)
        if m and method == "DELETE":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).remove_from_subject(
                user, m.group(1), m.group(2)
            )

        m = re.fullmatch(r"/api/teachers/subjects/([^/]+)/live-sessions", path)
        if m and method == "POST":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).create_live_session(user, m.group(1))

        m = re.fullmatch(r"/api/teachers/sessions/([^/]+)/close-live", path)
        if m and method == "POST":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).close_live_session(user, m.group(1))

        m = re.fullmatch(r"/api/teachers/subjects/([^/]+)/sessions", path)
        if m and method == "POST":
            user = _require_role("teacher", self.token, db, settings)
            matcher = _get_matcher(settings)
            return _make_attendance_service(db, matcher, settings).create_session(
                user, m.group(1), body.get("photo", "")
            )

        if method == "GET" and path == "/api/teachers/sessions":
            user = _require_role("teacher", self.token, db, settings)
            service = _make_attendance_service(db, None, settings)
            service.cleanup_expired_crops()
            return service.list_sessions(user)

        m = re.fullmatch(r"/api/teachers/sessions/([^/]+)", path)
        if m and method == "GET":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).get_session(user, m.group(1))

        m = re.fullmatch(r"/api/teachers/attendance/([^/]+)/review", path)
        if m and method == "POST":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).review_attendance(
                user, m.group(1), body.get("action", ""), body.get("student_id")
            )

        m = re.fullmatch(r"/api/teachers/sessions/([^/]+)/confirm", path)
        if m and method == "POST":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).confirm_session(user, m.group(1))

        m = re.fullmatch(r"/api/teachers/attendance/([^/]+)/crop", path)
        if m and method == "GET":
            user = _require_role("teacher", self.token, db, settings)
            return _make_attendance_service(db, None, settings).get_crop(user, m.group(1))

        m = re.fullmatch(r"/api/teachers/reports/([^/]+)/csv", path)
        if m and method == "GET":
            user = _require_role("teacher", self.token, db, settings)
            csv_text = _make_attendance_service(db, None, settings).export_report(user, m.group(1))
            return csv_text.encode("utf-8")

        m = re.fullmatch(r"/api/teachers/reports/([^/]+)", path)
        if m and method == "GET":
            user = _require_role("teacher", self.token, db, settings)
            frame = _make_attendance_service(db, None, settings).get_report(user, m.group(1))
            return frame.to_dict(orient="records")

        # Student routes
        if method == "POST" and path == "/api/students/enrol":
            user = _require_role("student", self.token, db, settings)
            matcher = _get_matcher(settings)
            return _make_attendance_service(db, matcher, settings).enrol_student(
                user, body.get("photos", [])
            )

        if method == "GET" and path == "/api/students/subjects":
            user = _require_role("student", self.token, db, settings)
            return _make_attendance_service(db, None, settings).list_student_subjects(user)

        if method == "POST" and path == "/api/students/join":
            user = _require_role("student", self.token, db, settings)
            return _make_attendance_service(db, None, settings).join_subject(
                user, body.get("subject_code", "")
            )

        if method == "GET" and path == "/api/students/attendance":
            user = _require_role("student", self.token, db, settings)
            return _make_attendance_service(db, None, settings).list_student_attendance(user)

        if method == "DELETE" and path == "/api/students/me":
            user = _require_role("student", self.token, db, settings)
            result = _make_attendance_service(db, None, settings).remove_self(user)
            _invalidate_user_cache("student", str(user["id"]))
            return result

        if method == "GET" and path == "/api/students/live-sessions":
            user = _require_role("student", self.token, db, settings)
            return _make_attendance_service(db, None, settings).list_student_live_sessions(user)

        if method == "POST" and path == "/api/students/live-check-in":
            user = _require_role("student", self.token, db, settings)
            matcher = _get_matcher(settings)
            return LiveService(db, matcher, settings).check_in(
                user,
                body.get("session_id", ""),
                body.get("straight_photo", ""),
                body.get("turned_photo", ""),
            )

        # Liveness routes
        if method == "POST" and path == "/api/liveness/start":
            user = _require_role("student", self.token, db, settings)
            return LivenessService(
                db, None, liveness_minutes=settings.liveness_minutes, present_threshold=settings.present_threshold
            ).start(user)

        if method == "POST" and path == "/api/liveness/submit":
            user = _require_role("student", self.token, db, settings)
            matcher = _get_matcher(settings)
            return LivenessService(
                db, matcher, liveness_minutes=settings.liveness_minutes, present_threshold=settings.present_threshold
            ).submit(user, body.get("straight_photo", ""), body.get("turned_photo", ""))

        raise ApiError(404, f"Unknown route: {method} {path}")

    def _call(self, method: str, path: str, body: dict | None = None):
        try:
            return self._dispatch(method, path, body)
        except ApiError:
            raise
        except AppError as exc:
            raise ApiError(exc.status_code, str(exc)) from exc
        except RuntimeError as exc:
            raise ApiError(500, str(exc)) from exc

    def get(self, path: str):
        return self._call("GET", path)

    def post(self, path: str, body: dict | None = None):
        return self._call("POST", path, body)

    def delete(self, path: str):
        return self._call("DELETE", path)

    def get_bytes(self, path: str) -> bytes:
        result = self._call("GET", path)
        return result if isinstance(result, bytes) else bytes(result)
