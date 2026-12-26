from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

API_DIR = Path(__file__).resolve().parents[1]

# Initial matching values. Environment variables can override them without
# changing the pipeline or spreading values through the application.
DEFAULT_PRESENT_THRESHOLD = 0.363
DEFAULT_REVIEW_THRESHOLD = 0.25
DEFAULT_MATCH_MARGIN = 0.05
DEFAULT_DETECTION_MAX_SIZE = 960
DEFAULT_YUNET_SCORE_THRESHOLD = 0.9
DEFAULT_YUNET_NMS_THRESHOLD = 0.3
DEFAULT_SFACE_BATCH_SIZE = 16
DEFAULT_MIN_FACE_SIZE = 12
DEFAULT_MAX_DETECTED_FACES = 100


def load_dotenv(path: Path = API_DIR / ".env") -> None:
    """Load a small .env file without adding python-dotenv."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_dotenv()


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser() if value else default


@dataclass(frozen=True)
class Settings:
    supabase_url: str
    supabase_service_role_key: str
    jwt_secret: str
    model_dir: Path
    temp_dir: Path
    present_threshold: float
    review_threshold: float
    liveness_minutes: int
    max_image_bytes: int
    match_margin: float = DEFAULT_MATCH_MARGIN
    detection_max_size: int = DEFAULT_DETECTION_MAX_SIZE
    yunet_score_threshold: float = DEFAULT_YUNET_SCORE_THRESHOLD
    yunet_nms_threshold: float = DEFAULT_YUNET_NMS_THRESHOLD
    sface_batch_size: int = DEFAULT_SFACE_BATCH_SIZE
    min_face_size: int = DEFAULT_MIN_FACE_SIZE
    max_detected_faces: int = DEFAULT_MAX_DETECTED_FACES

    @property
    def yunet_model(self) -> Path:
        return self.model_dir / "face_detection_yunet_2023mar.onnx"

    @property
    def sface_model(self) -> Path:
        return self.model_dir / "face_recognition_sface_2021dec.onnx"


@lru_cache
def get_settings() -> Settings:
    settings = Settings(
        supabase_url=os.getenv("SUPABASE_URL", ""),
        supabase_service_role_key=os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""),
        jwt_secret=os.getenv("JWT_SECRET", ""),
        model_dir=_path_from_env("MODEL_DIR", API_DIR / "models"),
        temp_dir=_path_from_env("TEMP_DIR", API_DIR / ".tmp" / "face_crops"),
        present_threshold=float(
            os.getenv("PRESENT_THRESHOLD", str(DEFAULT_PRESENT_THRESHOLD))
        ),
        review_threshold=float(
            os.getenv("REVIEW_THRESHOLD", str(DEFAULT_REVIEW_THRESHOLD))
        ),
        liveness_minutes=int(os.getenv("LIVENESS_MINUTES", "10")),
        max_image_bytes=int(os.getenv("MAX_IMAGE_BYTES", str(8 * 1024 * 1024))),
        match_margin=float(os.getenv("MATCH_MARGIN", str(DEFAULT_MATCH_MARGIN))),
        detection_max_size=int(
            os.getenv("DETECTION_MAX_SIZE", str(DEFAULT_DETECTION_MAX_SIZE))
        ),
        yunet_score_threshold=float(
            os.getenv("YUNET_SCORE_THRESHOLD", str(DEFAULT_YUNET_SCORE_THRESHOLD))
        ),
        yunet_nms_threshold=float(
            os.getenv("YUNET_NMS_THRESHOLD", str(DEFAULT_YUNET_NMS_THRESHOLD))
        ),
        sface_batch_size=int(
            os.getenv("SFACE_BATCH_SIZE", str(DEFAULT_SFACE_BATCH_SIZE))
        ),
        min_face_size=int(os.getenv("MIN_FACE_SIZE", str(DEFAULT_MIN_FACE_SIZE))),
        max_detected_faces=int(
            os.getenv("MAX_DETECTED_FACES", str(DEFAULT_MAX_DETECTED_FACES))
        ),
    )
    if not 0 <= settings.review_threshold < settings.present_threshold <= 1:
        raise RuntimeError(
            "Thresholds must satisfy 0 <= REVIEW_THRESHOLD < PRESENT_THRESHOLD <= 1."
        )
    if not 0 <= settings.match_margin <= 1:
        raise RuntimeError("MATCH_MARGIN must be between 0 and 1.")
    if settings.detection_max_size < 320 or settings.sface_batch_size < 1:
        raise RuntimeError("DETECTION_MAX_SIZE must be at least 320 and SFACE_BATCH_SIZE at least 1.")
    return settings
