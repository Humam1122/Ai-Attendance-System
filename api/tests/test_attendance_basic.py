import numpy as np

from app.attendance_service import AttendanceService
from conftest import FakeDB


class FakeMatcher:
    def enrol_photo_embeddings(self, photos):
        return [
            np.asarray([1.0, 0.0]),
            np.asarray([0.9, 0.1]),
            np.asarray([0.8, 0.2]),
        ]

    def enrol_photos(self, photos):
        return np.asarray([1.0, 0.0])


def make_student(db):
    return db.insert(
        "students",
        {
            "name": "Asha",
            "email": "asha@example.com",
            "password_hash": "hash",
            "consent_at": "2026-01-01T00:00:00+00:00",
        },
    )[0]


def test_join_subject_and_enrol_face():
    db = FakeDB()
    teacher = db.insert("teachers", {"name": "T", "email": "t@example.com", "password_hash": "h"})[0]
    student = make_student(db)
    subject = db.insert("subjects", {"teacher_id": teacher["id"], "name": "Math", "code": "MATH"})[0]
    service = AttendanceService(db, matcher=FakeMatcher())

    joined = service.join_subject(student, "math")
    assert joined["id"] == subject["id"]
    assert len(service.list_student_subjects(student)) == 1

    result = service.enrol_student(student, ["a", "b", "c"])
    assert result["photos_used"] == 3
    assert result["references_saved"] == 3
    assert len(db.select("face_embeddings", student_id=f"eq.{student['id']}")) == 3


def test_match_candidates_are_limited_to_subject_enrollment():
    db = FakeDB()
    teacher = db.insert(
        "teachers", {"id": "teacher-1", "name": "T", "email": "t@example.com", "password_hash": "h"}
    )[0]
    subject_a = db.insert(
        "subjects", {"id": "subject-a", "teacher_id": teacher["id"], "name": "Math", "code": "A"}
    )[0]
    subject_b = db.insert(
        "subjects", {"id": "subject-b", "teacher_id": teacher["id"], "name": "Science", "code": "B"}
    )[0]
    student_a = db.insert(
        "students", {"id": "student-a", "name": "Asha", "email": "a@example.com", "password_hash": "h"}
    )[0]
    student_b = db.insert(
        "students", {"id": "student-b", "name": "Bilal", "email": "b@example.com", "password_hash": "h"}
    )[0]
    db.insert(
        "enrollments",
        [
            {"subject_id": subject_a["id"], "student_id": student_a["id"]},
            {"subject_id": subject_b["id"], "student_id": student_b["id"]},
        ],
    )
    db.insert(
        "face_embeddings",
        [
            {"student_id": student_a["id"], "embedding": [1.0, 0.0]},
            {"student_id": student_a["id"], "embedding": [0.9, 0.1]},
            {"student_id": student_b["id"], "embedding": [1.0, 0.0]},
        ],
    )
    candidates = AttendanceService(db).get_match_candidates(subject_a["id"])
    assert len(candidates) == 2
    assert {row["student_id"] for row in candidates} == {student_a["id"]}


def test_removing_student_deletes_embedding():
    db = FakeDB()
    student = make_student(db)
    db.insert("face_embeddings", {"student_id": student["id"], "embedding": [1, 0]})
    service = AttendanceService(db)
    service.remove_self(student)
    assert db.select("face_embeddings") == []
    assert db.select("students") == []
