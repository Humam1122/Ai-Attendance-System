from __future__ import annotations

import html
from datetime import datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo

    PKT = ZoneInfo("Asia/Karachi")
except Exception:
    PKT = timezone(timedelta(hours=5))


def e(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def friendly_date(value: str | None) -> str:
    if not value:
        return "—"
    raw = str(value).strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(PKT)
        return dt.strftime("%b %d, %Y · %I:%M %p").replace(" 0", " ")
    except ValueError:
        return raw[:16].replace("T", " ")


def friendly_kind(kind: str | None) -> str:
    return "Live camera" if str(kind or "").lower() in {"live", "live_camera"} else "Class photo"


def friendly_status_label(status: str | None) -> str:
    mapping = {
        "present": "Present",
        "absent": "Absent",
        "review": "Needs check",
        "unknown": "Unrecognized",
        "open": "Open",
        "closed": "Done",
        "confirmed": "Done",
        "ready": "Ready",
        "awaiting_review": "Needs review",
        "processing": "Processing",
        "pass": "Passed",
        "fail": "Failed",
        "ok": "On track",
        "below": "Below 75%",
    }
    key = str(status or "unknown").lower().replace(" ", "_")
    return mapping.get(key, str(status or "Unknown").replace("_", " ").capitalize())


def friendly_confidence(score) -> str:
    if not isinstance(score, (int, float)):
        return "—"
    pct = max(0, min(100, int(round(score * 100))))
    return f"{pct}%"


def status_text(status: str | None, label: str | None = None) -> str:
    key = str(status or "muted").lower().replace(" ", "_")
    allowed = {
        "present", "absent", "review", "unknown", "open", "closed",
        "confirmed", "ready", "awaiting_review", "processing",
        "ok", "below", "fail", "warn", "bad", "muted",
    }
    if key not in allowed:
        key = "muted"
    text = label if label is not None else friendly_status_label(status)
    return f'<span class="status-text status-{e(key)}">{e(text)}</span>'


def rate_cell(percentage: float | int) -> str:
    pct = max(0.0, min(100.0, float(percentage or 0)))
    cls = "ok" if pct >= 75 else "low"
    text = f"{pct:.0f}%" if pct == int(pct) else f"{pct:.1f}%"
    return (
        f'<span class="pct-bar"><span class="pct-fill {cls}" style="width:{pct:.1f}%"></span></span>'
        f"{e(text)}"
    )


def table_html(
    headers: list[str],
    rows: list[list],
    empty_message: str = "No records.",
    raw_columns: set[int] | None = None,
) -> str:
    if not rows:
        return f'<div class="empty-note">{e(empty_message)}</div>'
    raw = raw_columns or set()
    head = "".join(f"<th>{e(h)}</th>" for h in headers)
    body = []
    for row in rows:
        cells = "".join(
            f"<td>{cell if idx in raw else e(cell)}</td>"
            for idx, cell in enumerate(row)
        )
        body.append(f"<tr>{cells}</tr>")
    return f'<table class="ui-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'
