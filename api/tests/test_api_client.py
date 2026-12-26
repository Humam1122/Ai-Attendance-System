import io
import json
import urllib.error

import pytest

from ui.api_client import ApiClient, ApiError, image_to_base64


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def test_api_client_sends_json_and_bearer_token():
    requests = []

    def opener(request, timeout):
        requests.append(request)
        return FakeResponse(b'{"ok": true}')

    client = ApiClient("https://api.example.com", token="secret", opener=opener)
    assert client.post("/api/example", {"value": 1}) == {"ok": True}
    request = requests[0]
    assert request.full_url == "https://api.example.com/api/example"
    assert request.get_header("Authorization") == "Bearer secret"
    assert json.loads(request.data) == {"value": 1}


def test_api_client_reads_error_detail():
    def opener(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            400,
            "Bad request",
            {},
            io.BytesIO(b'{"detail": "Choose a photo"}'),
        )

    client = ApiClient("https://api.example.com", opener=opener)
    with pytest.raises(ApiError) as error:
        client.get("/api/example")
    assert error.value.status == 400
    assert error.value.detail == "Choose a photo"


def test_image_to_base64_accepts_streamlit_upload_shape():
    class Upload:
        def getvalue(self):
            return b"image-bytes"

    assert image_to_base64(Upload()) == "aW1hZ2UtYnl0ZXM="
