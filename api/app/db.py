from __future__ import annotations

import http.client
import json
import ssl
import threading
import urllib.parse

from .errors import DatabaseError


class SupabaseDB:
    """Minimal Supabase PostgREST client with thread-local HTTP keep-alive."""

    def __init__(self, url: str, service_role_key: str, timeout: int = 30) -> None:
        if not url or not service_role_key:
            raise RuntimeError(
                "Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in api/.env."
            )
        if "your_" in url or "your_" in service_role_key:
            raise RuntimeError("Replace the Supabase placeholders in api/.env.")
        self.base_url = url.rstrip("/") + "/rest/v1"
        parsed = urllib.parse.urlparse(self.base_url)
        self._scheme = parsed.scheme.lower()
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._ssl_ctx = ssl.create_default_context() if self._scheme == "https" else None
        self._local = threading.local()
        self.service_role_key = service_role_key
        self.timeout = timeout

    def _get_conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self._scheme == "https":
                conn = http.client.HTTPSConnection(
                    self._host, self._port, timeout=self.timeout, context=self._ssl_ctx
                )
            else:
                conn = http.client.HTTPConnection(
                    self._host, self._port, timeout=self.timeout
                )
            self._local.conn = conn
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None

    def _request(self, method: str, table: str, params=None, body=None, prefer=None):
        query = urllib.parse.urlencode(params or {}, doseq=True)
        path = f"{self._base_path}/{table}"
        if query:
            path += "?" + query
        headers = {
            "apikey": self.service_role_key,
            "Authorization": f"Bearer {self.service_role_key}",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if prefer:
            headers["Prefer"] = prefer

        last_exc: Exception | None = None
        status = 0
        raw = b""
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request(method, path, body=data, headers=headers)
                response = conn.getresponse()
                status = response.status
                raw = response.read()
                last_exc = None
                break
            except (http.client.HTTPException, OSError) as exc:
                self._reset_conn()
                last_exc = exc
                if attempt == 1:
                    raise DatabaseError(f"Could not reach Supabase: {exc}") from exc

        if last_exc is not None:
            raise DatabaseError(f"Could not reach Supabase: {last_exc}") from last_exc

        if status >= 400:
            detail = raw.decode("utf-8", errors="replace")
            raise DatabaseError(f"Supabase returned HTTP {status}: {detail}")
        if not raw:
            return []
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DatabaseError("Supabase returned a non-JSON response.") from exc

    def select(self, table: str, **params):
        params.setdefault("select", "*")
        result = self._request("GET", table, params=params)
        return result if isinstance(result, list) else [result]

    def insert(self, table: str, rows):
        payload = rows if isinstance(rows, list) else [rows]
        result = self._request(
            "POST", table, body=payload, prefer="return=representation"
        )
        if isinstance(result, list):
            return result
        return [result] if result else payload

    def update(self, table: str, filters: dict, values: dict):
        if not filters:
            raise ValueError("Update filters are required.")
        result = self._request(
            "PATCH",
            table,
            params=filters,
            body=values,
            prefer="return=representation",
        )
        return result if isinstance(result, list) else [result] if result else []

    def delete(self, table: str, filters: dict):
        if not filters:
            raise ValueError("Delete filters are required.")
        result = self._request(
            "DELETE", table, params=filters, prefer="return=representation"
        )
        return result if isinstance(result, list) else [result] if result else []
