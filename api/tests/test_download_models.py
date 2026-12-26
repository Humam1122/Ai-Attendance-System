import pytest

from scripts.download_models import download_model


class PointerResponse:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        return b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\n"


def test_downloader_rejects_git_lfs_pointer_text(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.download_models.urllib.request.urlopen",
        lambda *args, **kwargs: PointerResponse(),
    )
    destination = tmp_path / "model.onnx"
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        download_model("https://example.com/model.onnx", destination)
    assert not destination.exists()
    assert not (tmp_path / "model.onnx.part").exists()
