from __future__ import annotations

import base64
import http.client
import json
import os
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def load_ui_env(path: Path | None = None) -> None:
    path = path or Path(__file__).resolve().parent / ".env"
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_api_url() -> str:
    return os.getenv("API_URL", "").strip().rstrip("/")


def image_to_base64(value) -> str:
    if value is None:
        raise ValueError("Choose an image first.")
    if isinstance(value, bytes):
        data = value
    elif hasattr(value, "getvalue"):
        data = value.getvalue()
    else:
        data = bytes(value)
    if not data:
        raise ValueError("The selected image is empty.")
    return base64.b64encode(data).decode("ascii")


_conn_local = threading.local()


class ApiClient:
    def __init__(self, base_url: str, token: str | None = None, opener=None) -> None:
        if not base_url or "your_" in base_url:
            raise ValueError("Set API_URL in ui/.env before starting the UI.")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.opener = opener
        parsed = urllib.parse.urlparse(self.base_url)
        self._scheme = parsed.scheme.lower()
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")

    def _get_conn(self) -> http.client.HTTPConnection:
        key = (self._scheme, self._host, self._port)
        conns = getattr(_conn_local, "conns", None)
        if conns is None:
            conns = {}
            _conn_local.conns = conns
        conn = conns.get(key)
        if conn is None:
            if self._scheme == "https":
                conn = http.client.HTTPSConnection(
                    self._host, self._port, timeout=60, context=ssl.create_default_context()
                )
            else:
                conn = http.client.HTTPConnection(self._host, self._port, timeout=60)
            conns[key] = conn
        return conn

    def _reset_conn(self) -> None:
        key = (self._scheme, self._host, self._port)
        conns = getattr(_conn_local, "conns", None)
        if conns and key in conns:
            try:
                conns[key].close()
            except Exception:
                pass
            conns.pop(key, None)

    def _parse_response(self, status: int, content: bytes, raw: bool):
        if status >= 400:
            detail = content.decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail).get("detail", detail)
            except (json.JSONDecodeError, AttributeError):
                pass
            raise ApiError(status, detail)
        if raw:
            return content
        if not content:
            return {}
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise ApiError(0, "The API returned an invalid JSON response.") from exc

    def _request(self, method: str, path: str, body=None, raw: bool = False):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json", "Connection": "keep-alive"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        # Keep compatibility with injected openers used in unit tests.
        if self.opener is not None:
            request = urllib.request.Request(
                self.base_url + path, data=data, headers=headers, method=method
            )
            try:
                with self.opener(request, timeout=60) as response:
                    content = response.read()
                    status = getattr(response, "status", 200)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                try:
                    detail = json.loads(detail).get("detail", detail)
                except (json.JSONDecodeError, AttributeError):
                    pass
                raise ApiError(exc.code, detail) from exc
            except urllib.error.URLError as exc:
                raise ApiError(0, f"Cannot reach the API: {exc.reason}") from exc
            return self._parse_response(status, content, raw)

        full_path = f"{self._base_path}{path}"
        status = 0
        content = b""
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request(method, full_path, body=data, headers=headers)
                response = conn.getresponse()
                status = response.status
                content = response.read()
                break
            except (http.client.HTTPException, OSError) as exc:
                self._reset_conn()
                if attempt == 1:
                    raise ApiError(0, f"Cannot reach the API: {exc}") from exc

        return self._parse_response(status, content, raw)

    def get(self, path: str):
        return self._request("GET", path)

    def post(self, path: str, body=None):
        return self._request("POST", path, body=body)

    def delete(self, path: str):
        return self._request("DELETE", path)

    def get_bytes(self, path: str) -> bytes:
        return self._request("GET", path, raw=True)
