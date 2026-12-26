from __future__ import annotations

import base64
import binascii
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import (
    DEFAULT_DETECTION_MAX_SIZE,
    DEFAULT_MAX_DETECTED_FACES,
    DEFAULT_MATCH_MARGIN,
    DEFAULT_MIN_FACE_SIZE,
    DEFAULT_PRESENT_THRESHOLD,
    DEFAULT_REVIEW_THRESHOLD,
    DEFAULT_SFACE_BATCH_SIZE,
    DEFAULT_YUNET_NMS_THRESHOLD,
    DEFAULT_YUNET_SCORE_THRESHOLD,
)
from .errors import ValidationError


class FacePipelineError(ValidationError):
    pass


@dataclass
class AnalyzedFace:
    face_row: np.ndarray
    embedding: np.ndarray
    crop: bytes


def normalize_embedding(embedding) -> np.ndarray:
    values = np.asarray(embedding, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise FacePipelineError("The face embedding is empty.")
    length = float(np.linalg.norm(values))
    if length == 0:
        raise FacePipelineError("The face embedding has zero length.")
    return values / length


def cosine_similarity(first, second) -> float:
    left = normalize_embedding(first)
    right = normalize_embedding(second)
    if left.shape != right.shape:
        raise FacePipelineError("Face embeddings have different sizes.")
    return float(np.dot(left, right))


def average_embeddings(embeddings) -> np.ndarray:
    values = [normalize_embedding(item) for item in embeddings]
    if not values:
        raise FacePipelineError("At least one embedding is required.")
    return normalize_embedding(np.mean(values, axis=0))


def classify_score(
    score: float,
    present_threshold: float,
    review_threshold: float,
    margin: float = 0.0,
    second_score: float | None = None,
) -> str:
    """Classify a match, sending close second choices to teacher review."""
    if score >= present_threshold:
        if second_score is None or score - second_score >= margin:
            return "present"
    if score >= review_threshold:
        return "review"
    return "unknown"


def same_person(
    first, second, threshold: float = DEFAULT_PRESENT_THRESHOLD
) -> bool:
    return cosine_similarity(first, second) >= threshold


def decode_image(photo: str | bytes, max_image_bytes: int = 8 * 1024 * 1024) -> np.ndarray:
    if isinstance(photo, str):
        value = photo.strip()
        if value.startswith("data:") and "," in value:
            value = value.split(",", 1)[1]
        try:
            data = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise FacePipelineError("The image is not valid base64.") from exc
    else:
        data = bytes(photo)

    if not data:
        raise FacePipelineError("The image is empty.")
    if len(data) > max_image_bytes:
        raise FacePipelineError("The image is too large.")

    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise FacePipelineError("The image could not be decoded. Use JPG, PNG, or WEBP.")
    return image


def check_landmarks(face_row, direction: str | None = None) -> tuple[bool, str]:
    """Check simple landmark geometry for a straight or turned photo.

    direction=None means straight. Otherwise direction is left or right and
    refers to the nose moving toward that side of the image.
    """
    face = np.asarray(face_row, dtype=np.float64).reshape(-1)
    if face.size < 14:
        return False, "Face landmarks are missing."

    right_eye = face[4:6]
    left_eye = face[6:8]
    nose = face[8:10]
    right_mouth = face[10:12]
    left_mouth = face[12:14]

    eye_distance = float(np.linalg.norm(left_eye - right_eye))
    face_width = max(float(face[2]), 1.0)
    if eye_distance < 5 or eye_distance < face_width * 0.08:
        return False, "Both eyes must be visible."

    eye_middle = (right_eye + left_eye) / 2
    nose_offset = float(nose[0] - eye_middle[0])
    mouth_middle = (right_mouth + left_mouth) / 2

    if nose[1] <= eye_middle[1] or mouth_middle[1] <= nose[1]:
        return False, "Keep your eyes, nose, and mouth visible."

    if direction is None:
        if abs(nose_offset) > eye_distance * 0.35:
            return False, "Keep your face straight for the first photo."
        return True, "Straight face landmarks look good."

    if direction not in {"left", "right"}:
        return False, "Unknown turn direction."

    required_offset = eye_distance * 0.12
    if direction == "right" and nose_offset < required_offset:
        return False, "Turn your head toward the right side of the photo."
    if direction == "left" and nose_offset > -required_offset:
        return False, "Turn your head toward the left side of the photo."
    if abs(nose_offset) > eye_distance * 1.5 or eye_distance < face_width * 0.15:
        return False, "Turn your head less so both eyes remain clear."
    return True, "Turned face landmarks look good."


class FaceMatcher:
    def __init__(
        self,
        yunet_path: str | Path,
        sface_path: str | Path,
        present_threshold: float = DEFAULT_PRESENT_THRESHOLD,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
        max_image_bytes: int = 8 * 1024 * 1024,
        detector=None,
        recognizer=None,
        detection_max_size: int = DEFAULT_DETECTION_MAX_SIZE,
        yunet_score_threshold: float = DEFAULT_YUNET_SCORE_THRESHOLD,
        yunet_nms_threshold: float = DEFAULT_YUNET_NMS_THRESHOLD,
        sface_batch_size: int = DEFAULT_SFACE_BATCH_SIZE,
        min_face_size: int = DEFAULT_MIN_FACE_SIZE,
        max_detected_faces: int = DEFAULT_MAX_DETECTED_FACES,
        match_margin: float = DEFAULT_MATCH_MARGIN,
    ) -> None:
        if not 0 <= review_threshold < present_threshold <= 1:
            raise ValueError("Thresholds must satisfy 0 <= review < present <= 1.")
        if detection_max_size < 320 or sface_batch_size < 1:
            raise ValueError("Invalid detection size or batch size.")
        if min_face_size < 1 or max_detected_faces < 1:
            raise ValueError("Face limits must be positive.")
        self.yunet_path = Path(yunet_path)
        self.sface_path = Path(sface_path)
        self.present_threshold = present_threshold
        self.review_threshold = review_threshold
        self.match_margin = match_margin
        self.max_image_bytes = max_image_bytes
        self.detection_max_size = detection_max_size
        self.yunet_score_threshold = yunet_score_threshold
        self.yunet_nms_threshold = yunet_nms_threshold
        self.sface_batch_size = sface_batch_size
        self.min_face_size = min_face_size
        self.max_detected_faces = max_detected_faces
        self._detector = detector
        self._recognizer = recognizer
        self._dnn_net = None
        self._batch_enabled = recognizer is None
        self._lock = threading.RLock()

    def _get_detector(self):
        if self._detector is None:
            if not self.yunet_path.exists():
                raise FacePipelineError(
                    f"YuNet model not found at {self.yunet_path}. "
                    "Run scripts/download_models.py first."
                )
            self._detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path),
                "",
                (320, 320),
                self.yunet_score_threshold,
                self.yunet_nms_threshold,
                5000,
            )
        return self._detector

    def _get_recognizer(self):
        if self._recognizer is None:
            if not self.sface_path.exists():
                raise FacePipelineError(
                    f"SFace model not found at {self.sface_path}. "
                    "Run scripts/download_models.py first."
                )
            self._recognizer = cv2.FaceRecognizerSF.create(str(self.sface_path), "")
        return self._recognizer

    def _get_dnn_net(self):
        if self._dnn_net is None:
            if not self.sface_path.exists():
                raise FacePipelineError(
                    f"SFace model not found at {self.sface_path}. "
                    "Run scripts/download_models.py first."
                )
            self._dnn_net = cv2.dnn.readNetFromONNX(str(self.sface_path))
        return self._dnn_net

    def detect(self, image: np.ndarray) -> list[np.ndarray]:
        """Detect at a bounded size, then scale landmarks back to the photo."""
        with self._lock:
            detector = self._get_detector()
            height, width = image.shape[:2]
            scale = min(1.0, self.detection_max_size / max(height, width))
            if scale < 1.0:
                detection_image = cv2.resize(
                    image,
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                detection_image = image
            detector.setInputSize((detection_image.shape[1], detection_image.shape[0]))
            result = detector.detect(detection_image)
            faces = result[1] if isinstance(result, (tuple, list)) and len(result) == 2 else result
            if faces is None:
                return []
            array = np.asarray(faces, dtype=np.float32)
            if array.size == 0:
                return []
            if array.ndim == 1:
                array = array.reshape(1, -1)

            detected = []
            for row in array:
                if row.size < 15:
                    continue
                row = row.copy()
                if scale < 1.0:
                    # The first 14 values are box/landmark coordinates; index 14 is score.
                    row[:14] /= scale
                if row[14] < self.yunet_score_threshold:
                    continue
                if row[2] < self.min_face_size or row[3] < self.min_face_size:
                    continue
                detected.append(row)
            detected.sort(key=lambda row: float(row[14]), reverse=True)
            return detected[: self.max_detected_faces]

    def embed_face(self, image: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        with self._lock:
            recognizer = self._get_recognizer()
            aligned = recognizer.alignCrop(image, face_row)
            feature = recognizer.feature(aligned)
            return normalize_embedding(feature)

    def embed_faces(self, image: np.ndarray, faces: list[np.ndarray]) -> list[np.ndarray]:
        """Embed faces in batches using OpenCV DNN when running real models."""
        if not faces:
            return []
        if not self._batch_enabled:
            return [self.embed_face(image, face) for face in faces]

        with self._lock:
            recognizer = self._get_recognizer()
            net = self._get_dnn_net()
            embeddings: list[np.ndarray] = []
            for start in range(0, len(faces), self.sface_batch_size):
                chunk = faces[start : start + self.sface_batch_size]
                aligned = [recognizer.alignCrop(image, face) for face in chunk]
                try:
                    blob = cv2.dnn.blobFromImages(
                        aligned,
                        scalefactor=1.0,
                        size=(112, 112),
                        swapRB=True,
                        crop=False,
                    )
                    net.setInput(blob)
                    output = net.forward()
                    if output.shape[0] != len(chunk):
                        raise ValueError("Unexpected batch output shape")
                    embeddings.extend(
                        normalize_embedding(row)
                        for row in output.reshape(len(chunk), -1)
                    )
                except (cv2.error, ValueError):
                    # Older OpenCV builds may not support dynamic batches.
                    embeddings.extend(
                        normalize_embedding(recognizer.feature(crop)) for crop in aligned
                    )
            return embeddings

    @staticmethod
    def _crop_bytes(image: np.ndarray, face_row: np.ndarray) -> bytes:
        x, y, width, height = [float(value) for value in face_row[:4]]
        if width <= 0 or height <= 0:
            raise FacePipelineError("The detected face has an invalid box.")
        margin_x = width * 0.1
        margin_y = height * 0.1
        image_height, image_width = image.shape[:2]
        left = max(0, int(x - margin_x))
        top = max(0, int(y - margin_y))
        right = min(image_width, int(x + width + margin_x))
        bottom = min(image_height, int(y + height + margin_y))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            raise FacePipelineError("The face crop is empty.")
        success, encoded = cv2.imencode(".jpg", crop)
        if not success:
            raise FacePipelineError("The face crop could not be encoded.")
        return encoded.tobytes()

    def analyze_photo(self, photo: str | bytes) -> AnalyzedFace:
        image = decode_image(photo, self.max_image_bytes)
        faces = self.detect(image)
        if len(faces) != 1:
            raise FacePipelineError(
                f"This photo must contain exactly one face; found {len(faces)}."
            )
        face = faces[0]
        embedding = self.embed_faces(image, [face])[0]
        return AnalyzedFace(face, embedding, self._crop_bytes(image, face))

    def enrol_photo_embeddings(self, photos: list[str | bytes]) -> list[np.ndarray]:
        if not 3 <= len(photos) <= 5:
            raise FacePipelineError("Enrol exactly 3 to 5 photos.")
        return [self.analyze_photo(photo).embedding for photo in photos]

    def enrol_photos(self, photos: list[str | bytes]) -> np.ndarray:
        """Backward-compatible averaged embedding for existing callers."""
        return average_embeddings(self.enrol_photo_embeddings(photos))

    def process_class_photo(self, photo: str | bytes) -> list[AnalyzedFace]:
        image = decode_image(photo, self.max_image_bytes)
        faces = self.detect(image)
        if not faces:
            raise FacePipelineError("No faces were detected in the class photo.")
        embeddings = self.embed_faces(image, faces)
        return [
            AnalyzedFace(face, embedding, self._crop_bytes(image, face))
            for face, embedding in zip(faces, embeddings)
        ]
