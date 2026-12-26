from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "api", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


class FakeDB:
    """Small in-memory stand-in for the Supabase repository in unit tests."""

    def __init__(self):
        self.tables = {}

    def _rows(self, table):
        return self.tables.setdefault(table, [])

    @staticmethod
    def _matches(row, filters):
        for key, expected in filters.items():
            if expected == "not.is.null":
                if row.get(key) is None:
                    return False
                continue
            if expected.startswith("eq."):
                if str(row.get(key)) != expected[3:]:
                    return False
            elif expected.startswith("in."):
                values = expected[3:].strip("()").split(",")
                if str(row.get(key)) not in values:
                    return False
            elif expected.startswith("lt."):
                if not row.get(key) or row[key] >= expected[3:]:
                    return False
            else:
                raise ValueError(f"Unsupported fake filter: {key}={expected}")
        return True

    def select(self, table, **params):
        filters = {key: value for key, value in params.items() if key not in {"select", "order", "limit"}}
        rows = [deepcopy(row) for row in self._rows(table) if self._matches(row, filters)]
        order = params.get("order")
        if order:
            key, direction = order.split(".")
            rows.sort(key=lambda row: row.get(key) or "", reverse=direction == "desc")
        limit = params.get("limit")
        if limit is not None:
            rows = rows[: int(limit)]
        return rows

    def insert(self, table, rows):
        if isinstance(rows, dict):
            rows = [rows]
        inserted = []
        for row in rows:
            item = deepcopy(row)
            item.setdefault("id", f"fake-{len(self._rows(table)) + 1}")
            item.setdefault("created_at", "2026-01-01T00:00:00+00:00")
            self._rows(table).append(item)
            inserted.append(deepcopy(item))
        return inserted

    def update(self, table, filters, values):
        updated = []
        for row in self._rows(table):
            if self._matches(row, filters):
                row.update(deepcopy(values))
                updated.append(deepcopy(row))
        return updated

    def delete(self, table, filters):
        kept = []
        deleted = []
        for row in self._rows(table):
            if self._matches(row, filters):
                deleted.append(deepcopy(row))
            else:
                kept.append(row)
        self.tables[table] = kept
        return deleted
