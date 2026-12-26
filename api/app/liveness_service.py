from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone

from .config import DEFAULT_PRESENT_THRESHOLD
from .errors import ValidationError
from .face_matching import FaceMatcher, check_landmarks, cosine_similarity


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


class LivenessService:
    def __init__(
        self,
        db,
        matcher: FaceMatcher | None,
        liveness_minutes: int = 10,
        present_threshold: float = DEFAULT_PRESENT_THRESHOLD,
    ) -> None:
        self.db = db
        self.matcher = matcher
        self.liveness_minutes = liveness_minutes
        self.present_threshold = present_threshold

    def start(self, student: dict) -> dict:
        if not self.db.select(
            "face_embeddings", student_id=f"eq.{student['id']}", select="id", limit="1"
        ):
            raise ValidationError("Enrol your face before starting liveness.")
        direction = secrets.choice(["left", "right"])
        self.db.update(
            "students",
            {"id": f"eq.{student['id']}"},
            {
                "liveness_direction": direction,
                "liveness_started_at": _iso_now(),
                "liveness_passed": None,
                "liveness_checked_at": None,
            },
        )
        return {
            "direction": direction,
            "expires_in_seconds": self.liveness_minutes * 60,
        }

    def _start_context(self, student: dict) -> tuple[str, list[dict]]:
        rows = self.db.select("students", id=f"eq.{student['id']}", limit="1")
        if not rows:
            raise ValidationError("Student not found.")
        current = rows[0]
        direction = current.get("liveness_direction")
        started = _parse_datetime(current.get("liveness_started_at"))
        if not direction or started is None:
            raise ValidationError("Start a liveness check first.")
        if datetime.now(timezone.utc) - started > timedelta(minutes=self.liveness_minutes):
            self.db.update(
                "students",
                {"id": f"eq.{student['id']}"},
                {"liveness_direction": None, "liveness_started_at": None},
            )
            raise ValidationError("The liveness check expired. Start a new one.")
        embedding_rows = self.db.select(
            "face_embeddings", student_id=f"eq.{student['id']}"
        )
        if not embedding_rows:
            raise ValidationError("Enrol your face before starting liveness.")
        return direction, embedding_rows

    def _record_result(self, student: dict, passed: bool) -> None:
        self.db.update(
            "students",
            {"id": f"eq.{student['id']}"},
            {
                "liveness_direction": None,
                "liveness_started_at": None,
                "liveness_passed": passed,
                "liveness_checked_at": _iso_now(),
            },
        )

    def submit_with_analysis(
        self, student: dict, straight_photo: str, turned_photo: str
    ) -> dict:
        if self.matcher is None:
            raise RuntimeError("Face matcher is not configured.")
        direction, embedding_rows = self._start_context(student)
        straight = self.matcher.analyze_photo(straight_photo)
        turned = self.matcher.analyze_photo(turned_photo)
        straight_ok, straight_reason = check_landmarks(straight.face_row)
        turned_ok, turned_reason = check_landmarks(turned.face_row, direction)

        straight_reference_score = max(
            cosine_similarity(straight.embedding, row["embedding"])
            for row in embedding_rows
        )
        turned_reference_score = max(
            cosine_similarity(turned.embedding, row["embedding"])
            for row in embedding_rows
        )
        pair_score = cosine_similarity(straight.embedding, turned.embedding)
        straight_match = straight_reference_score >= self.present_threshold
        turned_match = (
            turned_reference_score >= self.present_threshold
            and pair_score >= self.present_threshold
        )
        passed = straight_ok and turned_ok and straight_match and turned_match

        if not straight_ok:
            reason = straight_reason
        elif not turned_ok:
            reason = turned_reason
        elif not straight_match:
            reason = "The straight photo does not match your enrolled face."
        elif turned_reference_score < self.present_threshold:
            reason = "The turned photo does not match your enrolled face."
        elif pair_score < self.present_threshold:
            reason = "The two photos do not show the same person."
        else:
            reason = "Liveness check passed."

        # Photos are processed in memory and are never written to disk.
        self._record_result(student, passed)
        return {
            "passed": passed,
            "reason": reason,
            "direction": direction,
            "straight": straight,
            "turned": turned,
            "reference_score": straight_reference_score,
            "turned_reference_score": turned_reference_score,
            "pair_score": pair_score,
        }

    def submit(self, student: dict, straight_photo: str, turned_photo: str) -> dict:
        result = self.submit_with_analysis(student, straight_photo, turned_photo)
        return {"passed": result["passed"], "reason": result["reason"]}
