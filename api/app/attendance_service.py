from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .config import (
    DEFAULT_MATCH_MARGIN,
    DEFAULT_PRESENT_THRESHOLD,
    DEFAULT_REVIEW_THRESHOLD,
)
from .errors import NotFoundError, PermissionDenied, ValidationError
from .face_matching import FaceMatcher, classify_score, cosine_similarity

REPORT_COLUMNS = [
    "student_name",
    "present",
    "absent",
    "confirmed_sessions",
    "percentage",
    "flag",
]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _now().isoformat()


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (ValueError, AttributeError):
        return None


def _ids(rows: list[dict], key: str = "id") -> list[str]:
    return [str(row[key]) for row in rows if row.get(key) is not None]


def _in_filter(values: list[str]) -> str:
    return "in.(" + ",".join(values) + ")"


def calculate_report(
    students: list[dict],
    enrollments: list[dict],
    sessions: list[dict],
    attendance: list[dict],
) -> list[dict]:
    enrolled_ids = {str(row["student_id"]) for row in enrollments}
    confirmed_ids = {
        str(row["id"])
        for row in sessions
        if row.get("status") in {"confirmed", "closed"}
    }
    rows_by_student: dict[str, list[dict]] = {}
    for row in attendance:
        if row.get("student_id") is not None and str(row["session_id"]) in confirmed_ids:
            rows_by_student.setdefault(str(row["student_id"]), []).append(row)

    report = []
    for student in students:
        student_id = str(student["id"])
        if student_id not in enrolled_ids:
            continue
        student_rows = rows_by_student.get(student_id, [])
        present = sum(row.get("status") == "present" for row in student_rows)
        absent = sum(row.get("status") == "absent" for row in student_rows)
        total = len(confirmed_ids)
        percentage = round(present / total * 100, 1) if total else 0.0
        report.append(
            {
                "student_name": student.get("name", "Unknown student"),
                "present": present,
                "absent": absent,
                "confirmed_sessions": total,
                "percentage": percentage,
                "flag": "Below 75%" if total and percentage < 75 else "",
            }
        )
    return report


def match_embedding(
    embedding,
    candidates: list[dict],
    present_threshold: float,
    review_threshold: float,
    margin: float,
) -> dict:
    """Match against every reference and require a clear winning student."""
    scores_by_student: dict[str, list[float]] = {}
    for candidate in candidates:
        student_id = str(candidate["student_id"])
        score = cosine_similarity(embedding, candidate["embedding"])
        scores_by_student.setdefault(student_id, []).append(score)
    if not scores_by_student:
        return {
            "student_id": None,
            "score": -1.0,
            "second_score": None,
            "status": "unknown",
        }
    best_per_student = {
        student_id: max(scores) for student_id, scores in scores_by_student.items()
    }
    ranked = sorted(best_per_student.items(), key=lambda item: item[1], reverse=True)
    best_student_id, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else None
    status = classify_score(
        best_score,
        present_threshold,
        review_threshold,
        margin=margin,
        second_score=second_score,
    )
    return {
        "student_id": best_student_id,
        "score": best_score,
        "second_score": second_score,
        "status": status,
    }


class AttendanceService:
    def __init__(
        self,
        db,
        matcher: FaceMatcher | None = None,
        temp_dir: str | Path | None = None,
        present_threshold: float = DEFAULT_PRESENT_THRESHOLD,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
        match_margin: float = DEFAULT_MATCH_MARGIN,
    ) -> None:
        self.db = db
        self.matcher = matcher
        self.temp_dir = Path(temp_dir) if temp_dir else Path(".tmp/face_crops")
        self.present_threshold = present_threshold
        self.review_threshold = review_threshold
        self.match_margin = match_margin

    def _subject_for_teacher(self, teacher: dict, subject_id: str) -> dict:
        rows = self.db.select("subjects", id=f"eq.{subject_id}", limit="1")
        if not rows:
            raise NotFoundError("Subject not found.")
        subject = rows[0]
        if str(subject["teacher_id"]) != str(teacher["id"]):
            raise PermissionDenied("You do not own this subject.")
        return subject

    def _session_for_teacher(self, teacher: dict, session_id: str) -> dict:
        rows = self.db.select("sessions", id=f"eq.{session_id}", limit="1")
        if not rows:
            raise NotFoundError("Attendance session not found.")
        session = rows[0]
        if str(session["teacher_id"]) != str(teacher["id"]):
            raise PermissionDenied("You do not own this attendance session.")
        return session

    def _enrollments(self, subject_id: str) -> list[dict]:
        return self.db.select("enrollments", subject_id=f"eq.{subject_id}")

    def _students_for_enrollments(self, enrollments: list[dict]) -> list[dict]:
        student_ids = _ids(enrollments, "student_id")
        if not student_ids:
            return []
        return self.db.select("students", id=_in_filter(student_ids))

    def _embeddings_for_students(self, student_ids: list[str]) -> list[dict]:
        if not student_ids:
            return []
        return self.db.select("face_embeddings", student_id=_in_filter(student_ids))

    def get_match_candidates(self, subject_id: str) -> list[dict]:
        enrollments = self._enrollments(subject_id)
        students = self._students_for_enrollments(enrollments)
        student_ids = _ids(students)
        allowed = set(student_ids)
        embeddings = self._embeddings_for_students(student_ids)
        return [row for row in embeddings if str(row["student_id"]) in allowed]

    def create_subject(self, teacher: dict, name: str, code: str) -> dict:
        name = (name or "").strip()
        code = (code or "").strip().upper()
        if not name or not code:
            raise ValidationError("Subject name and code are required.")
        if self.db.select("subjects", code=f"eq.{code}", select="id", limit="1"):
            raise ValidationError("That subject code already exists.")
        return self.db.insert(
            "subjects", {"teacher_id": teacher["id"], "name": name, "code": code}
        )[0]

    def list_subjects(self, teacher: dict) -> list[dict]:
        return self.db.select(
            "subjects", teacher_id=f"eq.{teacher['id']}", order="created_at.desc"
        )

    def join_subject(self, student: dict, subject_code: str) -> dict:
        code = (subject_code or "").strip().upper()
        rows = self.db.select("subjects", code=f"eq.{code}", limit="1")
        if not rows:
            raise NotFoundError("No subject has that code.")
        subject = rows[0]
        existing = self.db.select(
            "enrollments",
            subject_id=f"eq.{subject['id']}",
            student_id=f"eq.{student['id']}",
            select="id",
            limit="1",
        )
        if existing:
            raise ValidationError("You have already joined this subject.")
        self.db.insert(
            "enrollments", {"subject_id": subject["id"], "student_id": student["id"]}
        )
        return subject

    def list_subject_students(self, teacher: dict, subject_id: str) -> list[dict]:
        self._subject_for_teacher(teacher, subject_id)
        enrollments = self._enrollments(subject_id)
        students = self._students_for_enrollments(enrollments)
        enrollment_by_student = {
            str(row["student_id"]): row for row in enrollments
        }
        return [
            {
                "student_id": student["id"],
                "name": student.get("name", ""),
                "email": student.get("email", ""),
                "enrollment_id": enrollment_by_student[str(student["id"])]["id"],
            }
            for student in students
            if str(student["id"]) in enrollment_by_student
        ]

    def list_student_subjects(self, student: dict) -> list[dict]:
        enrollments = self.db.select("enrollments", student_id=f"eq.{student['id']}")
        subject_ids = _ids(enrollments, "subject_id")
        if not subject_ids:
            return []
        subjects = self.db.select("subjects", id=_in_filter(subject_ids))
        by_id = {str(row["id"]): row for row in subjects}
        result = []
        for enrollment in enrollments:
            subject = by_id.get(str(enrollment["subject_id"]))
            if subject:
                result.append({**subject, "enrollment_id": enrollment["id"]})
        return result

    def enrol_student(self, student: dict, photos: list[str]) -> dict:
        if not student.get("consent_at"):
            raise PermissionDenied("Student consent is required before face enrolment.")
        if self.db.select(
            "face_embeddings", student_id=f"eq.{student['id']}", select="id", limit="1"
        ):
            raise ValidationError("This student already has a face embedding.")
        if self.matcher is None:
            raise RuntimeError("Face matcher is not configured.")
        if hasattr(self.matcher, "enrol_photo_embeddings"):
            embeddings = self.matcher.enrol_photo_embeddings(photos)
        else:
            # Compatibility with simple test/custom matchers.
            embeddings = [self.matcher.enrol_photos(photos)]
        self.db.insert(
            "face_embeddings",
            [
                {"student_id": student["id"], "embedding": embedding.tolist()}
                for embedding in embeddings
            ],
        )
        return {
            "enrolled": True,
            "photos_used": len(photos),
            "references_saved": len(embeddings),
        }

    def remove_self(self, student: dict) -> dict:
        student_id = student["id"]
        attendance_rows = self.db.select("attendance", student_id=f"eq.{student_id}")
        for row in attendance_rows:
            self._delete_crop(row.get("crop_path"))
        self.db.delete("face_embeddings", {"student_id": f"eq.{student_id}"})
        self.db.delete("enrollments", {"student_id": f"eq.{student_id}"})
        self.db.delete("attendance", {"student_id": f"eq.{student_id}"})
        self.db.delete("students", {"id": f"eq.{student_id}"})
        return {"removed": True}

    def remove_from_subject(self, teacher: dict, subject_id: str, student_id: str) -> dict:
        self._subject_for_teacher(teacher, subject_id)
        self.db.delete(
            "enrollments", {"subject_id": f"eq.{subject_id}", "student_id": f"eq.{student_id}"}
        )
        return {"removed": True}

    def list_student_attendance(self, student: dict) -> list[dict]:
        rows = self.db.select(
            "attendance", student_id=f"eq.{student['id']}", order="created_at.desc"
        )
        session_ids = _ids(rows, "session_id")
        if not session_ids:
            return []
        sessions = self.db.select("sessions", id=_in_filter(session_ids))
        session_by_id = {str(row["id"]): row for row in sessions}
        subject_ids = _ids(list(session_by_id.values()), "subject_id")
        subjects = self.db.select("subjects", id=_in_filter(subject_ids)) if subject_ids else []
        subject_by_id = {str(row["id"]): row for row in subjects}
        result = []
        for row in rows:
            session = session_by_id.get(str(row["session_id"]))
            if not session:
                continue
            subject = subject_by_id.get(str(session["subject_id"]), {})
            result.append(
                {
                    "attendance_id": row["id"],
                    "subject_name": subject.get("name", "Unknown subject"),
                    "session_date": session.get("created_at"),
                    "session_status": session.get("status"),
                    "session_kind": session.get("kind", "class_photo"),
                    "status": row["status"],
                    "method": row.get("method", "class_photo"),
                }
            )
        return result

    def create_session(
        self, teacher: dict, subject_id: str, class_photo: str
    ) -> dict:
        self._subject_for_teacher(teacher, subject_id)
        if self.matcher is None:
            raise RuntimeError("Face matcher is not configured.")
        enrollments = self._enrollments(subject_id)
        students = self._students_for_enrollments(enrollments)
        student_ids = _ids(students)
        embeddings = self._embeddings_for_students(student_ids)
        candidates = [row for row in embeddings if str(row["student_id"]) in set(student_ids)]

        # The class photo stays in memory. Only review/unknown crops are written later.
        faces = self.matcher.process_class_photo(class_photo)
        prepared = []
        matched_student_ids = set()
        for face in faces:
            match = match_embedding(
                face.embedding,
                candidates,
                self.present_threshold,
                self.review_threshold,
                self.match_margin,
            )
            best_score = match["score"]
            status = match["status"]
            student_id = match["student_id"] if status in {"present", "review"} else None
            note = None
            if student_id:
                if student_id in matched_student_ids:
                    status = "unknown"
                    student_id = None
                    note = "Duplicate face for a student already matched in this session."
                else:
                    # Reserve the student for both present and review rows.
                    matched_student_ids.add(student_id)

            attendance_id = str(uuid.uuid4())
            crop_path = f"{attendance_id}.jpg" if status in {"review", "unknown"} else None
            prepared.append(
                {
                    "id": attendance_id,
                    "student_id": student_id,
                    "status": status,
                    "score": best_score,
                    "note": note,
                    "crop_path": crop_path,
                    "crop": face.crop if crop_path else None,
                }
            )

        session_id = str(uuid.uuid4())
        self.db.insert(
            "sessions",
            {
                "id": session_id,
                "subject_id": subject_id,
                "teacher_id": teacher["id"],
                "kind": "class_photo",
                "status": "processing",
            },
        )
        saved_paths: list[Path] = []
        try:
            for item in prepared:
                if item["crop_path"] and item["crop"]:
                    path = self.temp_dir / item["crop_path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(item["crop"])
                    saved_paths.append(path)
                self.db.insert(
                    "attendance",
                    {
                        "id": item["id"],
                        "session_id": session_id,
                        "student_id": item["student_id"],
                        "status": item["status"],
                        "method": "class_photo",
                        "score": item["score"],
                        "note": item["note"],
                        "crop_path": item["crop_path"],
                    },
                )
            unresolved = any(
                item["status"] in {"review", "unknown"} for item in prepared
            )
            self.db.update(
                "sessions",
                {"id": f"eq.{session_id}"},
                {"status": "awaiting_review" if unresolved else "ready"},
            )
        except Exception:
            self.db.delete("attendance", {"session_id": f"eq.{session_id}"})
            self.db.delete("sessions", {"id": f"eq.{session_id}"})
            for path in saved_paths:
                path.unlink(missing_ok=True)
            raise
        return self.get_session(teacher, session_id)

    def list_sessions(self, teacher: dict) -> list[dict]:
        sessions = self.db.select(
            "sessions", teacher_id=f"eq.{teacher['id']}", order="created_at.desc"
        )
        subject_ids = _ids(sessions, "subject_id")
        subjects = self.db.select("subjects", id=_in_filter(subject_ids)) if subject_ids else []
        subject_by_id = {str(row["id"]): row for row in subjects}
        result = []
        for session in sessions:
            subject = subject_by_id.get(str(session["subject_id"]), {})
            result.append({**session, "subject_name": subject.get("name", "Unknown subject")})
        return result

    def get_session(self, teacher: dict, session_id: str) -> dict:
        session = self._session_for_teacher(teacher, session_id)
        subject = self._subject_for_teacher(teacher, session["subject_id"])
        rows = self.db.select("attendance", session_id=f"eq.{session_id}")
        student_ids = _ids(rows, "student_id")
        students = self.db.select("students", id=_in_filter(student_ids)) if student_ids else []
        student_by_id = {str(row["id"]): row for row in students}
        attendance = []
        for row in rows:
            student = student_by_id.get(str(row.get("student_id")), {})
            attendance.append(
                {
                    **row,
                    "student_name": student.get("name") if student else None,
                }
            )
        return {
            **session,
            "subject_name": subject["name"],
            "attendance": attendance,
        }

    def _refresh_session_status(self, session_id: str) -> None:
        sessions = self.db.select("sessions", id=f"eq.{session_id}", limit="1")
        if sessions and sessions[0].get("kind") == "live" and sessions[0].get("status") == "open":
            return
        rows = self.db.select("attendance", session_id=f"eq.{session_id}")
        unresolved = any(row["status"] in {"review", "unknown"} for row in rows)
        self.db.update(
            "sessions",
            {"id": f"eq.{session_id}"},
            {"status": "awaiting_review" if unresolved else "ready"},
        )

    def _delete_crop(self, crop_path: str | None) -> None:
        if not crop_path:
            return
        path = (self.temp_dir / crop_path).resolve()
        if path.parent != self.temp_dir.resolve():
            raise ValidationError("Invalid crop path.")
        path.unlink(missing_ok=True)

    def review_attendance(
        self, teacher: dict, attendance_id: str, action: str, student_id: str | None = None
    ) -> dict:
        rows = self.db.select("attendance", id=f"eq.{attendance_id}", limit="1")
        if not rows:
            raise NotFoundError("Attendance row not found.")
        row = rows[0]
        session = self._session_for_teacher(teacher, row["session_id"])
        if session.get("status") in {"confirmed", "closed"}:
            raise ValidationError("This attendance session is already confirmed.")
        if row["status"] not in {"review", "unknown"}:
            raise ValidationError("Only review or unknown rows can be reviewed.")

        if action == "confirm_present":
            if not row.get("student_id"):
                raise ValidationError("Choose a student before confirming this face.")
            values = {"status": "present", "crop_path": None}
        elif action == "mark_unknown":
            values = {"student_id": None, "status": "unknown"}
        elif action == "assign":
            if not student_id:
                raise ValidationError("Choose a student for this face.")
            enrollments = self._enrollments(session["subject_id"])
            if student_id not in _ids(enrollments, "student_id"):
                raise ValidationError("The selected student is not enrolled in this subject.")
            existing = self.db.select(
                "attendance",
                session_id=f"eq.{row['session_id']}",
                student_id=f"eq.{student_id}",
                select="id",
                limit="1",
            )
            if existing and str(existing[0]["id"]) != str(attendance_id):
                raise ValidationError("That student already has a row in this session.")
            values = {"student_id": student_id, "status": "present", "crop_path": None}
        elif action == "discard":
            self.db.delete("attendance", {"id": f"eq.{attendance_id}"})
            self._delete_crop(row.get("crop_path"))
            self._refresh_session_status(row["session_id"])
            return {"discarded": True}
        else:
            raise ValidationError("Unknown review action.")

        self.db.update("attendance", {"id": f"eq.{attendance_id}"}, values)
        if action in {"confirm_present", "assign"}:
            self._delete_crop(row.get("crop_path"))
        self._refresh_session_status(row["session_id"])
        return {"updated": True}

    def create_live_session(self, teacher: dict, subject_id: str) -> dict:
        self._subject_for_teacher(teacher, subject_id)
        existing = self.db.select(
            "sessions",
            subject_id=f"eq.{subject_id}",
            kind="eq.live",
            status="eq.open",
            select="id",
            limit="1",
        )
        if existing:
            raise ValidationError("Close the current live session before opening another.")
        return self.db.insert(
            "sessions",
            {
                "subject_id": subject_id,
                "teacher_id": teacher["id"],
                "kind": "live",
                "status": "open",
            },
        )[0]

    def _mark_missing_absent(self, session: dict, rows: list[dict]) -> None:
        enrollments = self._enrollments(session["subject_id"])
        existing_ids = {
            str(row["student_id"]) for row in rows if row.get("student_id") is not None
        }
        method = "live_camera" if session.get("kind") == "live" else "class_photo"
        for enrollment in enrollments:
            student_id = str(enrollment["student_id"])
            if student_id not in existing_ids:
                self.db.insert(
                    "attendance",
                    {
                        "id": str(uuid.uuid4()),
                        "session_id": session["id"],
                        "student_id": student_id,
                        "status": "absent",
                        "method": method,
                    },
                )

    def close_live_session(self, teacher: dict, session_id: str) -> dict:
        session = self._session_for_teacher(teacher, session_id)
        if session.get("kind") != "live" or session.get("status") != "open":
            raise ValidationError("This live session is not open.")
        rows = self.db.select("attendance", session_id=f"eq.{session_id}")
        if any(row["status"] in {"review", "unknown"} for row in rows):
            raise ValidationError("Resolve every review and unknown row before closing.")
        self._mark_missing_absent(session, rows)
        self.db.update(
            "sessions",
            {"id": f"eq.{session_id}"},
            {"status": "closed", "confirmed_at": _iso_now()},
        )
        return self.get_session(teacher, session_id)

    def list_student_live_sessions(self, student: dict) -> list[dict]:
        enrollments = self.db.select("enrollments", student_id=f"eq.{student['id']}")
        subject_ids = _ids(enrollments, "subject_id")
        if not subject_ids:
            return []
        sessions = self.db.select(
            "sessions", subject_id=_in_filter(subject_ids), order="created_at.desc"
        )
        subjects = self.db.select("subjects", id=_in_filter(subject_ids))
        subject_by_id = {str(row["id"]): row for row in subjects}
        result = []
        for session in sessions:
            kind = session.get("kind", "class_photo")
            status = session.get("status")
            # Camera check-in belongs to a teacher-opened live session. Class-photo
            # sessions are matched from the uploaded class photo by the teacher.
            if kind != "live" or status != "open":
                continue
            subject = subject_by_id.get(str(session["subject_id"]), {})
            result.append(
                {
                    "id": session["id"],
                    "subject_id": session["subject_id"],
                    "subject_name": subject.get("name", "Unknown subject"),
                    "kind": kind,
                    "status": status,
                    "created_at": session.get("created_at"),
                }
            )
        return result

    def get_student_session(self, student: dict, session_id: str) -> dict:
        rows = self.db.select("sessions", id=f"eq.{session_id}", limit="1")
        if not rows:
            raise NotFoundError("Attendance session not found.")
        session = rows[0]
        enrolled = self.db.select(
            "enrollments",
            subject_id=f"eq.{session['subject_id']}",
            student_id=f"eq.{student['id']}",
            select="id",
            limit="1",
        )
        if not enrolled:
            raise PermissionDenied("You are not enrolled in this subject.")
        kind = session.get("kind", "class_photo")
        status = session.get("status")
        if kind != "live" or status != "open":
            raise ValidationError("This session is not accepting live check-ins.")
        subjects = self.db.select("subjects", id=f"eq.{session['subject_id']}", limit="1")
        subject_name = subjects[0].get("name", "Unknown subject") if subjects else "Unknown subject"
        return {**session, "subject_name": subject_name}

    def record_live_attendance(
        self,
        student: dict,
        session: dict,
        status: str,
        score: float,
        note: str | None = None,
        crop: bytes | None = None,
    ) -> dict:
        if status not in {"present", "review", "unknown"}:
            raise ValidationError("Invalid live attendance status.")
        current = self.db.select("sessions", id=f"eq.{session['id']}", limit="1")
        if (
            not current
            or current[0].get("kind", "class_photo") != "live"
            or current[0].get("status") != "open"
        ):
            raise ValidationError("This live session is not open for check-in.")
        session = current[0]
        enrolled = self.db.select(
            "enrollments",
            subject_id=f"eq.{session['subject_id']}",
            student_id=f"eq.{student['id']}",
            select="id",
            limit="1",
        )
        if not enrolled:
            raise PermissionDenied("You are not enrolled in this subject.")
        existing = self.db.select(
            "attendance",
            session_id=f"eq.{session['id']}",
            student_id=f"eq.{student['id']}",
            limit="1",
        )
        if existing and existing[0].get("status") == "present":
            return {
                "attendance_id": existing[0]["id"],
                "status": "present",
                "message": "You are already marked present.",
            }
        if existing and existing[0].get("status") == "absent":
            raise ValidationError("This attendance session is already closed.")

        attendance_id = existing[0]["id"] if existing else str(uuid.uuid4())
        crop_path = (
            f"{attendance_id}.jpg"
            if status in {"review", "unknown"} and crop
            else None
        )
        if crop_path:
            path = self.temp_dir / crop_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(crop)
        values = {
            "status": status,
            "score": score,
            "method": "live_camera",
            "note": note,
            "crop_path": crop_path,
        }
        if existing:
            old_crop = existing[0].get("crop_path")
            self.db.update("attendance", {"id": f"eq.{attendance_id}"}, values)
            if old_crop and old_crop != crop_path:
                self._delete_crop(old_crop)
        else:
            self.db.insert(
                "attendance",
                {
                    "id": attendance_id,
                    "session_id": session["id"],
                    "student_id": student["id"],
                    **values,
                },
            )
        if session.get("kind", "class_photo") != "live":
            self._refresh_session_status(session["id"])
        return {"attendance_id": attendance_id, "status": status}

    def confirm_session(self, teacher: dict, session_id: str) -> dict:
        session = self._session_for_teacher(teacher, session_id)
        if session.get("kind") == "live":
            raise ValidationError("Use the close-live-session action for live sessions.")
        rows = self.db.select("attendance", session_id=f"eq.{session_id}")
        if any(row["status"] in {"review", "unknown"} for row in rows):
            raise ValidationError("Resolve every review and unknown row before confirming.")
        self._mark_missing_absent(session, rows)
        self.db.update(
            "sessions",
            {"id": f"eq.{session_id}"},
            {"status": "confirmed", "confirmed_at": _iso_now()},
        )
        return self.get_session(teacher, session_id)

    def get_crop(self, teacher: dict, attendance_id: str) -> bytes:
        rows = self.db.select("attendance", id=f"eq.{attendance_id}", limit="1")
        if not rows:
            raise NotFoundError("Attendance row not found.")
        row = rows[0]
        self._session_for_teacher(teacher, row["session_id"])
        crop_path = row.get("crop_path")
        if not crop_path:
            raise NotFoundError("No temporary crop is stored for this row.")
        path = (self.temp_dir / crop_path).resolve()
        if path.parent != self.temp_dir.resolve():
            raise ValidationError("Invalid crop path.")
        created = _parse_datetime(row.get("created_at"))
        expired = created is not None and _now() - created > timedelta(hours=24)
        if path.exists() and not expired:
            modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            expired = _now() - modified > timedelta(hours=24)
        if expired or not path.exists():
            path.unlink(missing_ok=True)
            self.db.update(
                "attendance", {"id": f"eq.{attendance_id}"}, {"crop_path": None}
            )
            raise NotFoundError("The temporary crop has expired or is missing.")
        return path.read_bytes()

    def cleanup_expired_crops(self) -> None:
        rows = self.db.select("attendance", crop_path="not.is.null")
        for row in rows:
            created = _parse_datetime(row.get("created_at"))
            expired = created is not None and _now() - created > timedelta(hours=24)
            path = (self.temp_dir / row["crop_path"]).resolve()
            if path.parent != self.temp_dir.resolve():
                continue
            if path.exists() and not expired:
                modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
                expired = _now() - modified > timedelta(hours=24)
            if expired or not path.exists():
                path.unlink(missing_ok=True)
                self.db.update(
                    "attendance", {"id": f"eq.{row['id']}"}, {"crop_path": None}
                )
        if self.temp_dir.exists():
            for path in self.temp_dir.glob("*.jpg"):
                modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
                if _now() - modified > timedelta(hours=24):
                    path.unlink(missing_ok=True)

    def get_report(self, teacher: dict, subject_id: str) -> pd.DataFrame:
        self._subject_for_teacher(teacher, subject_id)
        enrollments = self._enrollments(subject_id)
        students = self._students_for_enrollments(enrollments)
        sessions = [
            row
            for row in self.db.select("sessions", subject_id=f"eq.{subject_id}")
            if row.get("status") in {"confirmed", "closed"}
        ]
        session_ids = _ids(sessions)
        attendance = (
            self.db.select("attendance", session_id=_in_filter(session_ids))
            if session_ids
            else []
        )
        rows = calculate_report(students, enrollments, sessions, attendance)
        return pd.DataFrame(rows, columns=REPORT_COLUMNS)

    def export_report(self, teacher: dict, subject_id: str) -> str:
        return self.get_report(teacher, subject_id).to_csv(index=False)
