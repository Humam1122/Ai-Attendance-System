from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app.errors import ValidationError
from app.face_matching import AnalyzedFace, check_landmarks
from app.liveness_service import LivenessService
from conftest import FakeDB


def face_row(nose_x=55, eye_distance=30):
    left_eye_x = 55 + eye_distance / 2
    right_eye_x = 55 - eye_distance / 2
    return np.asarray(
        [
            10,
            10,
            100,
            100,
            right_eye_x,
            40,
            left_eye_x,
            40,
            nose_x,
            55,
            45,
            75,
            65,
            75,
            1,
        ],
        dtype=np.float32,
    )


def test_landmark_checks_for_straight_left_and_right():
    assert check_landmarks(face_row())[0]
    assert check_landmarks(face_row(nose_x=75), "right")[0]
    assert check_landmarks(face_row(nose_x=35), "left")[0]
    assert not check_landmarks(face_row(nose_x=75), "left")[0]
    assert not check_landmarks(face_row(eye_distance=2))[0]


class FakeLivenessMatcher:
    def __init__(self, turned_embedding=None, turned_nose_x=75):
        self.turned_embedding = turned_embedding or [1.0, 0.0]
        self.turned_nose_x = turned_nose_x

    def analyze_photo(self, photo):
        if photo == "straight":
            return AnalyzedFace(face_row(), np.asarray([1.0, 0.0]), b"")
        return AnalyzedFace(
            face_row(nose_x=self.turned_nose_x),
            np.asarray(self.turned_embedding),
            b"",
        )


def make_student(db):
    student = db.insert(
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
    db.insert(
        "face_embeddings", {"student_id": student["id"], "embedding": [1.0, 0.0]}
    )
    return student


def test_liveness_passes_for_same_person_and_correct_turn():
    db = FakeDB()
    student = make_student(db)
    service = LivenessService(db, FakeLivenessMatcher())
    result = service.submit(student, "straight", "turned")
    assert result["passed"] is True
    updated = db.select("students", id=f"eq.{student['id']}")[0]
    assert updated["liveness_passed"] is True
    assert updated["liveness_direction"] is None


def test_liveness_fails_for_wrong_turn_or_different_person():
    db = FakeDB()
    student = make_student(db)
    service = LivenessService(db, FakeLivenessMatcher(turned_nose_x=35))
    result = service.submit(student, "straight", "turned")
    assert result["passed"] is False

    db.update(
        "students",
        {"id": f"eq.{student['id']}"},
        {
            "liveness_direction": "right",
            "liveness_started_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    service = LivenessService(
        db, FakeLivenessMatcher(turned_embedding=[0.0, 1.0])
    )
    result = service.submit(student, "straight", "turned")
    assert result["passed"] is False


def test_liveness_start_route_does_not_require_a_matcher():
    from app.main import start_liveness

    db = FakeDB()
    student = make_student(db)
    settings = SimpleNamespace(liveness_minutes=10, present_threshold=0.363)
    result = start_liveness(db=db, settings=settings, user=student)
    assert result["direction"] in {"left", "right"}


def test_liveness_requires_an_unexpired_start():
    db = FakeDB()
    student = make_student(db)
    db.update(
        "students",
        {"id": f"eq.{student['id']}"},
        {
            "liveness_started_at": (
                datetime.now(timezone.utc) - timedelta(minutes=30)
            ).isoformat()
        },
    )
    service = LivenessService(db, FakeLivenessMatcher())
    with pytest.raises(ValidationError, match="expired"):
        service.submit(student, "straight", "turned")
