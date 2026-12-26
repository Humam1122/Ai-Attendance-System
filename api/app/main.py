from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .attendance_service import AttendanceService
from .auth_service import AuthService
from .config import Settings, get_settings
from .db import SupabaseDB
from .errors import AppError, InvalidCredentials, PermissionDenied
from .face_matching import FaceMatcher
from .live_service import LiveService
from .liveness_service import LivenessService
from .schemas import (
    ClassPhotoRequest,
    EnrolRequest,
    JoinRequest,
    LiveCheckInRequest,
    LivenessSubmitRequest,
    LoginRequest,
    RegisterRequest,
    ReviewRequest,
    SubjectCreate,
)
from .security import create_token, decode_token


@asynccontextmanager
async def lifespan(_):
    settings = get_settings()
    configured = (
        settings.supabase_url
        and settings.supabase_service_role_key
        and "your_" not in settings.supabase_url
        and "your_" not in settings.supabase_service_role_key
    )
    if not configured:
        yield
        return

    db = SupabaseDB(settings.supabase_url, settings.supabase_service_role_key)
    service = make_attendance_service(db, None, settings)

    async def cleanup_loop() -> None:
        while True:
            try:
                await asyncio.to_thread(service.cleanup_expired_crops)
            except Exception as exc:
                print(f"Temporary crop cleanup failed: {exc}")
            await asyncio.sleep(3600)

    task = asyncio.create_task(cleanup_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Face Attendance API", version="1.0.0", lifespan=lifespan)
bearer = HTTPBearer(auto_error=False)


def get_settings_dep() -> Settings:
    return get_settings()


@lru_cache
def _cached_db(url: str, service_role_key: str) -> SupabaseDB:
    return SupabaseDB(url, service_role_key)


def get_db(settings: Settings = Depends(get_settings_dep)) -> SupabaseDB:
    return _cached_db(settings.supabase_url, settings.supabase_service_role_key)


_USER_CACHE_TTL = 30.0
_user_cache_lock = threading.Lock()
_user_cache: dict[tuple[str, str], tuple[float, dict]] = {}


def _invalidate_user_cache(role: str, user_id: str) -> None:
    with _user_cache_lock:
        _user_cache.pop((role, str(user_id)), None)


@lru_cache
def build_matcher(settings: Settings) -> FaceMatcher:
    return FaceMatcher(
        settings.yunet_model,
        settings.sface_model,
        present_threshold=settings.present_threshold,
        review_threshold=settings.review_threshold,
        max_image_bytes=settings.max_image_bytes,
        match_margin=settings.match_margin,
        detection_max_size=settings.detection_max_size,
        yunet_score_threshold=settings.yunet_score_threshold,
        yunet_nms_threshold=settings.yunet_nms_threshold,
        sface_batch_size=settings.sface_batch_size,
        min_face_size=settings.min_face_size,
        max_detected_faces=settings.max_detected_faces,
    )


def get_matcher(settings: Settings = Depends(get_settings_dep)) -> FaceMatcher:
    return build_matcher(settings)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: SupabaseDB = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Login token is required.")
    try:
        payload = decode_token(credentials.credentials, settings.jwt_secret)
    except InvalidCredentials as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    role = payload.get("role")
    if role not in {"teacher", "student"} or not payload.get("sub"):
        raise HTTPException(status_code=401, detail="Invalid login token.")
    user_id = str(payload["sub"])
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
        raise HTTPException(status_code=401, detail="User no longer exists.")
    user = dict(rows[0])
    user["role"] = role
    with _user_cache_lock:
        _user_cache[cache_key] = (now, dict(user))
    return user
    user = rows[0]
    user["role"] = role
    return user


def require_role(role: str):
    def dependency(user: dict = Depends(get_current_user)) -> dict:
        if user["role"] != role:
            raise HTTPException(status_code=403, detail=f"{role} role required.")
        return user

    return dependency


def public_user(user: dict) -> dict:
    return {
        key: user[key]
        for key in ("id", "name", "email", "role")
        if key in user
    }


def make_attendance_service(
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


def get_attendance_service(
    db: SupabaseDB = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> AttendanceService:
    """Use the same configured crop directory and thresholds on every route."""
    return make_attendance_service(db, None, settings)


LIVE_DIR = Path(__file__).resolve().parents[1] / "live"


@app.get("/live", include_in_schema=False)
def live_camera_page():
    return FileResponse(LIVE_DIR / "index.html", media_type="text/html")


@app.get("/live.js", include_in_schema=False)
def live_camera_script():
    return FileResponse(LIVE_DIR / "live.js", media_type="text/javascript")


@app.get("/live.css", include_in_schema=False)
def live_camera_styles():
    return FileResponse(LIVE_DIR / "live.css", media_type="text/css")


@app.exception_handler(AppError)
async def app_error_handler(request, exc: AppError):
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request, exc: RuntimeError):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/auth/register")
def register(data: RegisterRequest, db: SupabaseDB = Depends(get_db)):
    if data.role != "student":
        raise PermissionDenied(
            "Teacher accounts are created with scripts/create_teacher.py."
        )
    user = AuthService(db).register_student(
        data.name, data.email, data.password, data.consent
    )
    return {"id": user["id"], "message": "Student registered with consent."}


@app.post("/api/auth/login")
def login(
    data: LoginRequest,
    db: SupabaseDB = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
):
    user = AuthService(db).login(data.role, data.email, data.password)
    token = create_token(user, user["role"], settings.jwt_secret)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": public_user(user),
    }


@app.get("/api/auth/me")
def me(user: dict = Depends(get_current_user)):
    return public_user(user)


# Teacher routes: every route checks the teacher role and ownership.
@app.post("/api/teachers/subjects")
def create_subject(
    data: SubjectCreate,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.create_subject(user, data.name, data.code)


@app.get("/api/teachers/subjects")
def list_subjects(
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.list_subjects(user)


@app.get("/api/teachers/subjects/{subject_id}/students")
def list_subject_students(
    subject_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.list_subject_students(user, subject_id)


@app.delete("/api/teachers/subjects/{subject_id}/students/{student_id}")
def remove_student_from_subject(
    subject_id: str,
    student_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.remove_from_subject(user, subject_id, student_id)


@app.post("/api/teachers/subjects/{subject_id}/live-sessions")
def create_live_attendance_session(
    subject_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.create_live_session(user, subject_id)


@app.post("/api/teachers/sessions/{session_id}/close-live")
def close_live_attendance_session(
    session_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.close_live_session(user, session_id)


@app.post("/api/teachers/subjects/{subject_id}/sessions")
def create_attendance_session(
    subject_id: str,
    data: ClassPhotoRequest,
    db: SupabaseDB = Depends(get_db),
    matcher: FaceMatcher = Depends(get_matcher),
    settings: Settings = Depends(get_settings_dep),
    user: dict = Depends(require_role("teacher")),
):
    return make_attendance_service(db, matcher, settings).create_session(
        user, subject_id, data.photo
    )


@app.get("/api/teachers/sessions")
def list_attendance_sessions(
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    service.cleanup_expired_crops()
    return service.list_sessions(user)


@app.get("/api/teachers/sessions/{session_id}")
def get_attendance_session(
    session_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.get_session(user, session_id)


@app.post("/api/teachers/attendance/{attendance_id}/review")
def review_attendance_row(
    attendance_id: str,
    data: ReviewRequest,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.review_attendance(user, attendance_id, data.action, data.student_id)


@app.post("/api/teachers/sessions/{session_id}/confirm")
def confirm_attendance_session(
    session_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    return service.confirm_session(user, session_id)


@app.get("/api/teachers/attendance/{attendance_id}/crop")
def get_attendance_crop(
    attendance_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    content = service.get_crop(user, attendance_id)
    return Response(content=content, media_type="image/jpeg")


@app.get("/api/teachers/reports/{subject_id}/csv")
def export_attendance_report(
    subject_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    csv_text = service.export_report(user, subject_id)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="attendance-report.csv"'},
    )


@app.get("/api/teachers/reports/{subject_id}")
def get_attendance_report(
    subject_id: str,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("teacher")),
):
    frame = service.get_report(user, subject_id)
    return frame.to_dict(orient="records")


# Student routes: every route checks the student role.
@app.post("/api/students/enrol")
def enrol_student(
    data: EnrolRequest,
    db: SupabaseDB = Depends(get_db),
    matcher: FaceMatcher = Depends(get_matcher),
    settings: Settings = Depends(get_settings_dep),
    user: dict = Depends(require_role("student")),
):
    return make_attendance_service(db, matcher, settings).enrol_student(
        user, data.photos
    )


@app.get("/api/students/subjects")
def list_student_subjects(
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("student")),
):
    return service.list_student_subjects(user)


@app.post("/api/students/join")
def join_student_subject(
    data: JoinRequest,
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("student")),
):
    return service.join_subject(user, data.subject_code)


@app.get("/api/students/attendance")
def list_own_attendance(
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("student")),
):
    return service.list_student_attendance(user)


@app.delete("/api/students/me")
def remove_own_account(
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("student")),
):
    result = service.remove_self(user)
    _invalidate_user_cache("student", str(user["id"]))
    return result


@app.get("/api/students/live-sessions")
def list_live_sessions_for_student(
    service: AttendanceService = Depends(get_attendance_service),
    user: dict = Depends(require_role("student")),
):
    return service.list_student_live_sessions(user)


@app.post("/api/students/live-check-in")
def live_attendance_check_in(
    data: LiveCheckInRequest,
    db: SupabaseDB = Depends(get_db),
    matcher: FaceMatcher = Depends(get_matcher),
    settings: Settings = Depends(get_settings_dep),
    user: dict = Depends(require_role("student")),
):
    return LiveService(db, matcher, settings).check_in(
        user, data.session_id, data.straight_photo, data.turned_photo
    )


# Liveness routes are student-only and do not store either photo.
@app.post("/api/liveness/start")
def start_liveness(
    db: SupabaseDB = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    user: dict = Depends(require_role("student")),
):
    # Starting a check only stores a direction and expiry; no model is needed.
    return LivenessService(
        db,
        None,
        liveness_minutes=settings.liveness_minutes,
        present_threshold=settings.present_threshold,
    ).start(user)


@app.post("/api/liveness/submit")
def submit_liveness(
    data: LivenessSubmitRequest,
    db: SupabaseDB = Depends(get_db),
    matcher: FaceMatcher = Depends(get_matcher),
    settings: Settings = Depends(get_settings_dep),
    user: dict = Depends(require_role("student")),
):
    return LivenessService(
        db,
        matcher,
        liveness_minutes=settings.liveness_minutes,
        present_threshold=settings.present_threshold,
    ).submit(user, data.straight_photo, data.turned_photo)
