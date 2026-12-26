from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from app.attendance_service import AttendanceService, match_embedding
from app.config import Settings
from app.errors import ValidationError
from app.face_matching import AnalyzedFace
from app.live_service import LiveService
from conftest import FakeDB


def settings_for(tmp_path, margin=0.05):
    return Settings(
        supabase_url="",
        supabase_service_role_key="",
        jwt_secret="",
        model_dir=Path("/tmp"),
        temp_dir=tmp_path,
        present_threshold=0.363,
        review_threshold=0.25,
        liveness_minutes=10,
        max_image_bytes=8 * 1024 * 1024,
        match_margin=margin,
    )


def face_row(nose_x=55):
    return np.asarray(
        [10, 10, 100, 100, 40, 40, 70, 40, nose_x, 55, 45, 75, 65, 75, 1],
        dtype=np.float32,
    )


class FakeLiveMatcher:
    def __init__(self, turned_embedding=None, turned_nose_x=75):
        self.turned_embedding = turned_embedding or [1.0, 0.0]
        self.turned_nose_x = turned_nose_x

    def analyze_photo(self, photo):
        if photo == "straight":
            return AnalyzedFace(face_row(), np.asarray([1.0, 0.0]), b"straight-crop")
        return AnalyzedFace(
            face_row(nose_x=self.turned_nose_x),
            np.asarray(self.turned_embedding),
            b"turned-crop",
        )


def make_setup(db, close_competitor=False):
    teacher = db.insert(
        "teachers", {"name": "Teacher", "email": "t@example.com", "password_hash": "h"}
    )[0]
    subject = db.insert(
        "subjects", {"teacher_id": teacher["id"], "name": "Math", "code": "MATH"}
    )[0]
    asha = db.insert(
        "students",
        {
            "name": "Asha",
            "email": "asha@example.com",
            "password_hash": "h",
            "consent_at": "2026-01-01T00:00:00+00:00",
            "liveness_direction": "right",
            "liveness_started_at": datetime.now(timezone.utc).isoformat(),
        },
    )[0]
    bilal = db.insert(
        "students",
        {
            "name": "Bilal",
            "email": "bilal@example.com",
            "password_hash": "h",
            "consent_at": "2026-01-01T00:00:00+00:00",
        },
    )[0]
    for student in (asha, bilal):
        db.insert("enrollments", {"subject_id": subject["id"], "student_id": student["id"]})
    db.insert(
        "face_embeddings",
        [
            {"student_id": asha["id"], "embedding": [1.0, 0.0]},
            {"student_id": asha["id"], "embedding": [0.9, 0.1]},
        ],
    )
    db.insert(
        "face_embeddings",
        {
            "student_id": bilal["id"],
            "embedding": [0.99, 0.01] if close_competitor else [0.0, 1.0],
        },
    )
    session = db.insert(
        "sessions",
        {
            "subject_id": subject["id"],
            "teacher_id": teacher["id"],
            "kind": "live",
            "status": "open",
        },
    )[0]
    return teacher, subject, asha, bilal, session


def test_route_service_uses_configured_crop_directory_and_thresholds(tmp_path):
    from types import SimpleNamespace

    from app.main import get_attendance_service

    settings = SimpleNamespace(
        temp_dir=tmp_path,
        present_threshold=0.4,
        review_threshold=0.2,
        match_margin=0.1,
    )
    service = get_attendance_service(db=FakeDB(), settings=settings)
    assert service.temp_dir == tmp_path
    assert service.present_threshold == 0.4
    assert service.review_threshold == 0.2
    assert service.match_margin == 0.1


def test_close_competitor_requires_review_instead_of_present():
    candidates = [
        {"student_id": "asha", "embedding": [1.0, 0.0]},
        {"student_id": "bilal", "embedding": [0.99, 0.01]},
    ]
    clear = match_embedding([1.0, 0.0], candidates, 0.363, 0.25, 0.0)
    ambiguous = match_embedding([1.0, 0.0], candidates, 0.363, 0.25, 0.05)
    assert clear["status"] == "present"
    assert ambiguous["status"] == "review"


def test_live_check_in_marks_present_and_close_marks_missing_absent(tmp_path):
    db = FakeDB()
    teacher, subject, asha, bilal, session = make_setup(db)
    service = LiveService(db, FakeLiveMatcher(), settings_for(tmp_path))
    available = AttendanceService(db).list_student_live_sessions(asha)
    assert [row["id"] for row in available] == [session["id"]]

    result = service.check_in(asha, session["id"], "straight", "turned")
    assert result["status"] == "present"
    row = db.select("attendance", session_id=f"eq.{session['id']}", student_id=f"eq.{asha['id']}")[0]
    assert row["method"] == "live_camera"

    closed = AttendanceService(db).close_live_session(teacher, session["id"])
    assert closed["status"] == "closed"
    statuses = {row["student_name"]: row["status"] for row in closed["attendance"]}
    assert statuses["Asha"] == "present"
    assert statuses["Bilal"] == "absent"
    with pytest.raises(ValidationError, match="not accepting"):
        AttendanceService(db).get_student_session(asha, session["id"])


def test_failed_liveness_does_not_create_attendance(tmp_path):
    db = FakeDB()
    teacher, subject, asha, bilal, session = make_setup(db)
    service = LiveService(
        db, FakeLiveMatcher(turned_embedding=[0.0, 1.0]), settings_for(tmp_path)
    )
    result = service.check_in(asha, session["id"], "straight", "turned")
    assert result["status"] == "fail"
    assert db.select("attendance", session_id=f"eq.{session['id']}") == []


def test_class_photo_session_cannot_be_used_for_camera_check_in(tmp_path):
    db = FakeDB()
    teacher, subject, asha, bilal, session = make_setup(db)
    db.update("sessions", {"id": f"eq.{session['id']}"}, {"kind": "class_photo", "status": "ready"})
    service = LiveService(db, FakeLiveMatcher(), settings_for(tmp_path))
    with pytest.raises(ValidationError, match="not accepting live check-ins"):
        service.check_in(asha, session["id"], "straight", "turned")
    assert db.select("attendance") == []


def test_close_live_match_is_saved_for_teacher_review(tmp_path):
    db = FakeDB()
    teacher, subject, asha, bilal, session = make_setup(db, close_competitor=True)
    service = LiveService(db, FakeLiveMatcher(), settings_for(tmp_path, margin=0.05))
    result = service.check_in(asha, session["id"], "straight", "turned")
    assert result["status"] == "review"
    row = db.select("attendance", session_id=f"eq.{session['id']}")[0]
    assert row["status"] == "review"
    assert row["method"] == "live_camera"
    assert (tmp_path / row["crop_path"]).exists()
