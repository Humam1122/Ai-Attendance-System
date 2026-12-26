from __future__ import annotations

from .attendance_service import AttendanceService, match_embedding
from .config import Settings
from .face_matching import FaceMatcher, cosine_similarity
from .liveness_service import LivenessService


class LiveService:
    """Coordinates camera liveness and attendance for one student check-in."""

    def __init__(self, db, matcher: FaceMatcher, settings: Settings) -> None:
        self.db = db
        self.matcher = matcher
        self.settings = settings
        self.attendance = AttendanceService(
            db,
            matcher=matcher,
            temp_dir=settings.temp_dir,
            present_threshold=settings.present_threshold,
            review_threshold=settings.review_threshold,
            match_margin=settings.match_margin,
        )
        self.liveness = LivenessService(
            db,
            matcher,
            liveness_minutes=settings.liveness_minutes,
            present_threshold=settings.present_threshold,
        )

    def check_in(
        self,
        student: dict,
        session_id: str,
        straight_photo: str,
        turned_photo: str,
    ) -> dict:
        # Validate the session before spending time on face inference.
        session = self.attendance.get_student_session(student, session_id)
        evaluation = self.liveness.submit_with_analysis(
            student, straight_photo, turned_photo
        )
        if not evaluation["passed"]:
            return {
                "status": "fail",
                "passed": False,
                "reason": evaluation["reason"],
                "session_id": session_id,
            }

        candidates = self.attendance.get_match_candidates(session["subject_id"])
        match = match_embedding(
            evaluation["straight"].embedding,
            candidates,
            self.settings.present_threshold,
            self.settings.review_threshold,
            self.settings.match_margin,
        )
        own_scores = [
            cosine_similarity(evaluation["straight"].embedding, row["embedding"])
            for row in candidates
            if str(row["student_id"]) == str(student["id"])
        ]
        own_score = max(own_scores) if own_scores else -1.0

        if match["student_id"] != str(student["id"]):
            status = "unknown" if match["score"] < self.settings.review_threshold else "review"
            score = own_score
            note = "The live face did not match your enrolled references."
        else:
            status = match["status"]
            score = match["score"]
            note = None if status == "present" else "Live check-in needs teacher review."

        result = self.attendance.record_live_attendance(
            student,
            session,
            status,
            score,
            note=note,
            crop=evaluation["straight"].crop if status != "present" else None,
        )
        if result["status"] == "present":
            reason = result.get("message", "Live attendance marked present.")
        elif result["status"] == "review":
            reason = "Live check-in sent for teacher review."
        else:
            reason = "No confident match. Teacher review is required."
        return {
            "status": result["status"],
            "passed": result["status"] == "present",
            "reason": reason,
            "session_id": session_id,
            "attendance_id": result["attendance_id"],
        }
