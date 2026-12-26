import numpy as np
import pytest

from app.face_matching import (
    FaceMatcher,
    FacePipelineError,
    average_embeddings,
    classify_score,
    cosine_similarity,
    normalize_embedding,
)


class FakeDetector:
    def __init__(self, faces):
        self.faces = faces

    def setInputSize(self, size):
        self.input_size = size

    def detect(self, image):
        if not self.faces:
            return 0, None
        return 0, np.asarray(self.faces, dtype=np.float32)


class FakeRecognizer:
    def alignCrop(self, image, face_row):
        return image

    def feature(self, aligned):
        return np.asarray([[3.0, 4.0]], dtype=np.float32)


def face_row():
    return np.asarray(
        [10, 10, 100, 100, 40, 40, 70, 40, 55, 55, 45, 75, 65, 75, 0.99],
        dtype=np.float32,
    )


def matcher_with_faces(faces, monkeypatch):
    monkeypatch.setattr(
        "app.face_matching.decode_image",
        lambda photo, max_image_bytes: np.zeros((120, 120, 3), dtype=np.uint8),
    )
    return FaceMatcher(
        "unused-yunet.onnx",
        "unused-sface.onnx",
        detector=FakeDetector(faces),
        recognizer=FakeRecognizer(),
    )


def test_cosine_similarity_and_average_embedding():
    first = np.asarray([1.0, 0.0])
    second = np.asarray([2.0, 0.0])
    assert cosine_similarity(first, second) == pytest.approx(1.0)
    averaged = average_embeddings([first, second])
    assert np.linalg.norm(averaged) == pytest.approx(1.0)
    assert normalize_embedding([3.0, 4.0]).tolist() == pytest.approx([0.6, 0.8])


def test_score_classification_uses_both_thresholds():
    assert classify_score(0.8, 0.363, 0.25) == "present"
    assert classify_score(0.3, 0.363, 0.25) == "review"
    assert classify_score(0.1, 0.363, 0.25) == "unknown"


def test_enrolment_rejects_zero_or_multiple_faces(monkeypatch):
    no_face = matcher_with_faces([], monkeypatch)
    with pytest.raises(FacePipelineError, match="exactly one face"):
        no_face.enrol_photos(["a", "b", "c"])

    two_faces = matcher_with_faces([face_row(), face_row()], monkeypatch)
    with pytest.raises(FacePipelineError, match="exactly one face"):
        two_faces.enrol_photos(["a", "b", "c"])


def test_enrolment_requires_three_to_five_photos(monkeypatch):
    matcher = matcher_with_faces([face_row()], monkeypatch)
    with pytest.raises(FacePipelineError, match="3 to 5"):
        matcher.enrol_photos(["only-one"])


def test_enrolment_returns_one_normalized_embedding(monkeypatch):
    matcher = matcher_with_faces([face_row()], monkeypatch)
    embedding = matcher.enrol_photos(["a", "b", "c"])
    assert embedding.shape == (2,)
    assert np.linalg.norm(embedding) == pytest.approx(1.0)
