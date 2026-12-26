import numpy as np

from app.attendance_service import AttendanceService, calculate_report
from app.face_matching import AnalyzedFace
from conftest import FakeDB


def test_report_percentages_and_75_percent_flag():
    students = [{"id": "s1", "name": "Asha"}, {"id": "s2", "name": "Bilal"}]
    enrollments = [
        {"student_id": "s1"},
        {"student_id": "s2"},
    ]
    sessions = [
        {"id": "session1", "status": "confirmed"},
        {"id": "session2", "status": "confirmed"},
    ]
    attendance = [
        {"session_id": "session1", "student_id": "s1", "status": "present"},
        {"session_id": "session2", "student_id": "s1", "status": "absent"},
        {"session_id": "session1", "student_id": "s2", "status": "present"},
        {"session_id": "session2", "student_id": "s2", "status": "present"},
    ]
    report = {row["student_name"]: row for row in calculate_report(students, enrollments, sessions, attendance)}
    assert report["Asha"]["percentage"] == 50.0
    assert report["Asha"]["flag"] == "Below 75%"
    assert report["Bilal"]["percentage"] == 100.0
    assert report["Bilal"]["flag"] == ""


def make_teacher_subject_and_students(db):
    teacher = db.insert(
        "teachers", {"name": "Teacher", "email": "t@example.com", "password_hash": "h"}
    )[0]
    subject = db.insert(
        "subjects", {"teacher_id": teacher["id"], "name": "Math", "code": "MATH"}
    )[0]
    students = []
    for name in ("Asha", "Bilal"):
        student = db.insert(
            "students",
            {
                "name": name,
                "email": f"{name.lower()}@example.com",
                "password_hash": "h",
                "consent_at": "2026-01-01T00:00:00+00:00",
            },
        )[0]
        students.append(student)
        db.insert("enrollments", {"subject_id": subject["id"], "student_id": student["id"]})
    return teacher, subject, students


class FakeClassMatcher:
    def process_class_photo(self, photo):
        return [
            AnalyzedFace(
                np.asarray([0, 0, 100, 100, 40, 40, 70, 40, 55, 55, 45, 75, 65, 75, 1]),
                np.asarray([1.0, 0.0]),
                b"known-crop",
            ),
            AnalyzedFace(
                np.asarray([0, 0, 100, 100, 40, 40, 70, 40, 55, 55, 45, 75, 65, 75, 1]),
                np.asarray([0.0, 1.0]),
                b"unknown-crop",
            ),
        ]


def test_review_discard_confirm_and_crop_cleanup(tmp_path):
    db = FakeDB()
    teacher, subject, students = make_teacher_subject_and_students(db)
    db.insert(
        "face_embeddings",
        {"student_id": students[0]["id"], "embedding": [1.0, 0.0]},
    )
    service = AttendanceService(
        db, matcher=FakeClassMatcher(), temp_dir=tmp_path
    )

    session = service.create_session(teacher, subject["id"], "class-photo")
    assert session["status"] == "awaiting_review"
    assert [row["status"] for row in session["attendance"]].count("present") == 1
    unknown = next(row for row in session["attendance"] if row["status"] == "unknown")
    crop_path = tmp_path / unknown["crop_path"]
    assert crop_path.exists()

    service.review_attendance(teacher, unknown["id"], "discard")
    assert not crop_path.exists()
    confirmed = service.confirm_session(teacher, session["id"])
    assert confirmed["status"] == "confirmed"
    statuses = {row["student_name"]: row["status"] for row in confirmed["attendance"]}
    assert statuses["Asha"] == "present"
    assert statuses["Bilal"] == "absent"


def test_confirm_waits_for_unresolved_review_rows(tmp_path):
    db = FakeDB()
    teacher, subject, students = make_teacher_subject_and_students(db)
    session = db.insert(
        "sessions",
        {"subject_id": subject["id"], "teacher_id": teacher["id"], "status": "awaiting_review"},
    )[0]
    row = db.insert(
        "attendance",
        {"session_id": session["id"], "student_id": students[0]["id"], "status": "review"},
    )[0]
    service = AttendanceService(db, temp_dir=tmp_path)

    import pytest
    from app.errors import ValidationError

    with pytest.raises(ValidationError, match="Resolve"):
        service.confirm_session(teacher, session["id"])
    service.review_attendance(teacher, row["id"], "confirm_present")
    confirmed = service.confirm_session(teacher, session["id"])
    assert confirmed["status"] == "confirmed"


def test_confirmed_session_cannot_be_reviewed():
    import pytest

    from app.errors import ValidationError

    db = FakeDB()
    teacher, subject, students = make_teacher_subject_and_students(db)
    session = db.insert(
        "sessions",
        {
            "subject_id": subject["id"],
            "teacher_id": teacher["id"],
            "status": "confirmed",
            "kind": "class_photo",
        },
    )[0]
    row = db.insert(
        "attendance",
        {
            "session_id": session["id"],
            "student_id": students[0]["id"],
            "status": "review",
        },
    )[0]
    service = AttendanceService(db)
    with pytest.raises(ValidationError, match="already confirmed"):
        service.review_attendance(teacher, row["id"], "discard")


class DuplicateReviewMatcher:
    def process_class_photo(self, photo):
        embedding = np.asarray([0.3, float(np.sqrt(0.91))])
        face = np.asarray([0, 0, 100, 100, 40, 40, 70, 40, 55, 55, 45, 75, 65, 75, 1])
        return [
            AnalyzedFace(face, embedding, b"first-crop"),
            AnalyzedFace(face, embedding, b"second-crop"),
        ]


def test_duplicate_review_face_becomes_unknown_instead_of_duplicate_student_row(tmp_path):
    db = FakeDB()
    teacher, subject, students = make_teacher_subject_and_students(db)
    db.insert(
        "face_embeddings",
        {"student_id": students[0]["id"], "embedding": [1.0, 0.0]},
    )
    service = AttendanceService(db, matcher=DuplicateReviewMatcher(), temp_dir=tmp_path)
    session = service.create_session(teacher, subject["id"], "class-photo")
    statuses = [row["status"] for row in session["attendance"]]
    assert statuses.count("review") == 1
    assert statuses.count("unknown") == 1
    assigned_ids = [row["student_id"] for row in session["attendance"] if row["student_id"]]
    assert len(assigned_ids) == 1
