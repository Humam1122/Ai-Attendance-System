from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path

import streamlit as st

try:
    from .api_client import ApiError, image_to_base64
    from .components import (
        e,
        friendly_confidence,
        friendly_date,
        friendly_kind,
        friendly_status_label,
        rate_cell,
        status_text,
        table_html,
    )
    from .local_client import LocalClient, load_secrets_into_env
except ImportError:  # Supports: streamlit run ui/app.py
    from api_client import ApiError, image_to_base64
    from components import (
        e,
        friendly_confidence,
        friendly_date,
        friendly_kind,
        friendly_status_label,
        rate_cell,
        status_text,
        table_html,
    )
    from local_client import LocalClient, load_secrets_into_env

try:
    load_secrets_into_env(st.secrets)
except Exception:
    pass

st.set_page_config(page_title="Face Attendance", layout="wide", initial_sidebar_state="expanded")


def load_styles() -> None:
    css_path = Path(__file__).resolve().parent / "styles.css"
    if css_path.exists():
        st.html(f"<style>{css_path.read_text(encoding='utf-8')}</style>")


load_styles()


def new_client(token: str | None = None) -> LocalClient:
    return LocalClient(token=token)


def show_error(exc: Exception) -> None:
    st.error(exc.detail if isinstance(exc, ApiError) else str(exc))


@st.cache_data(ttl=20, show_spinner=False)
def _cached_get(token: str | None, path: str):
    return LocalClient(token=token).get(path)


@st.cache_data(ttl=30, show_spinner=False)
def _cached_get_bytes(token: str | None, path: str) -> bytes:
    return LocalClient(token=token).get_bytes(path)


def invalidate_cache() -> None:
    _cached_get.clear()
    _cached_get_bytes.clear()


def safe_get(client: LocalClient, path: str):
    try:
        return _cached_get(client.token, path)
    except ApiError as exc:
        show_error(exc)
        return None


def safe_get_bytes(client: LocalClient, path: str) -> bytes | None:
    try:
        return _cached_get_bytes(client.token, path)
    except ApiError as exc:
        show_error(exc)
        return None


_SESSION_FILE = Path(__file__).resolve().parents[1] / ".tmp" / "ui_sessions.json"
_SESSION_TTL = 12 * 3600
_session_lock = threading.Lock()


def _load_sessions() -> dict[str, dict]:
    try:
        if _SESSION_FILE.exists():
            data = json.loads(_SESSION_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                now = time.time()
                return {k: v for k, v in data.items() if now - float(v.get("created_at", 0)) < _SESSION_TTL}
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return {}


def _write_sessions(data: dict[str, dict]) -> None:
    try:
        _SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SESSION_FILE.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass


def _save_session(token: str, user: dict) -> None:
    sid = secrets.token_urlsafe(24)
    with _session_lock:
        data = _load_sessions()
        data[sid] = {"token": token, "user": user, "created_at": time.time()}
        _write_sessions(data)
    st.query_params["s"] = sid


def _clear_session() -> None:
    sid = st.query_params.get("s")
    if sid:
        with _session_lock:
            data = _load_sessions()
            if sid in data:
                data.pop(sid, None)
                _write_sessions(data)
    st.query_params.pop("s", None)
    invalidate_cache()
    st.session_state.clear()


def _restore_session() -> None:
    if "token" in st.session_state:
        return
    sid = st.query_params.get("s")
    if not sid:
        return
    with _session_lock:
        entry = _load_sessions().get(sid)
    if not entry or not entry.get("token"):
        st.query_params.pop("s", None)
        return
    try:
        user = new_client(entry["token"]).get("/api/auth/me")
        st.session_state.token = entry["token"]
        st.session_state.user = user
    except (ApiError, ValueError):
        with _session_lock:
            data = _load_sessions()
            data.pop(sid, None)
            _write_sessions(data)
        st.query_params.pop("s", None)


def notify(kind: str, message: str) -> None:
    """Persist a toast + notice across st.rerun() so users always see the result."""
    st.session_state["pending_notice"] = (kind, message)


def _flush_notice() -> None:
    notice = st.session_state.pop("pending_notice", None)
    if not notice:
        return
    kind, message = notice
    st.toast(message)
    if kind == "success":
        st.success(message)
    elif kind == "warning":
        st.warning(message)
    elif kind == "error":
        st.error(message)
    else:
        st.info(message)


def heading(title: str, subtitle: str = "") -> None:
    sub = f'<p class="page-sub">{e(subtitle)}</p>' if subtitle else ""
    st.html(f'<h1 class="page-title">{e(title)}</h1>{sub}')


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def login_screen() -> None:
    _, col, _ = st.columns([1.2, 1.3, 1.2])
    with col:
        st.write("")
        st.write("")
        st.markdown("### Face Attendance")
        with st.container(key="auth-card"):
            login_tab, register_tab = st.tabs(["Sign in", "Student sign up"])
            with login_tab:
                with st.form("login_form"):
                    role = st.selectbox(
                        "Role",
                        ["teacher", "student"],
                        format_func=lambda r: "Teacher" if r == "teacher" else "Student",
                        key="login_role",
                    )
                    email = st.text_input("Email", key="login_email")
                    password = st.text_input("Password", type="password", key="login_password")
                    submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
                if submitted:
                    try:
                        result = new_client().post(
                            "/api/auth/login",
                            {"role": role, "email": email, "password": password},
                        )
                        invalidate_cache()
                        st.session_state.token = result["access_token"]
                        st.session_state.user = result["user"]
                        _save_session(result["access_token"], result["user"])
                        st.rerun()
                    except (ApiError, ValueError) as exc:
                        show_error(exc)
            with register_tab:
                with st.form("register_form"):
                    name = st.text_input("Full name", key="register_name")
                    email = st.text_input("Email", key="register_email")
                    password = st.text_input("Password", type="password", key="register_password")
                    consent = st.checkbox("I consent to my face photos being used for attendance.", key="register_consent")
                    submitted = st.form_submit_button("Create account", type="primary", width="stretch")
                if submitted:
                    if not consent:
                        st.error("Consent is required.")
                    else:
                        try:
                            new_client().post(
                                "/api/auth/register",
                                {
                                    "name": name,
                                    "email": email,
                                    "password": password,
                                    "consent": consent,
                                    "role": "student",
                                },
                            )
                            st.success("Account created. Switch to Sign in.")
                        except (ApiError, ValueError) as exc:
                            show_error(exc)
        st.caption("Teacher accounts are created via scripts/create_teacher.py.")


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------

def teacher_create_class(client: ApiClient) -> None:
    heading("New class")
    col, _ = st.columns([1.2, 1])
    with col:
        with st.form("create_subject_form", clear_on_submit=True):
            name = st.text_input("Class name", placeholder="Computer Vision", key="subj_new_name")
            code = st.text_input("Join code", placeholder="CS401", key="subj_new_code")
            submitted = st.form_submit_button("Create class", type="primary")
        if submitted:
            if not name.strip() or not code.strip():
                st.error("Enter both a class name and join code.")
            else:
                try:
                    created = client.post("/api/teachers/subjects", {"name": name.strip(), "code": code.strip()})
                    invalidate_cache()
                    st.session_state.selected_subject_id = str(created["id"])
                    notify("success", f"Created {name.strip()} ({code.strip()}).")
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)


def _teacher_take_attendance(client: ApiClient, subject: dict, subject_sessions: list[dict]) -> None:
    sid = str(subject["id"])
    open_live = [s for s in subject_sessions if s.get("kind") == "live" and s.get("status") == "open"]

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Class photo**")
        photo = st.file_uploader(
            "JPG, PNG, or WEBP",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"class_photo_{sid}",
        )
        if photo is not None:
            st.image(photo, width="stretch")
        if st.button("Process photo", type="primary", key=f"proc_{sid}"):
            if photo is None:
                st.error("Upload a photo first.")
            else:
                with st.spinner("Matching faces…"):
                    try:
                        res = client.post(
                            f"/api/teachers/subjects/{sid}/sessions",
                            {"photo": image_to_base64(photo)},
                        )
                        invalidate_cache()
                        status_label = friendly_status_label(res.get("status"))
                        notify("success", f"Class photo processed ({status_label}). Open the Attendance tab to view or finalize.")
                        st.rerun()
                    except (ApiError, ValueError) as exc:
                        show_error(exc)

    with right:
        st.markdown("**Live camera**")
        if open_live:
            st.caption("Live session is open. Students can check in from their Classes tab.")
            if st.button("Close session", key=f"close_quick_{open_live[0]['id']}"):
                try:
                    client.post(f"/api/teachers/sessions/{open_live[0]['id']}/close-live")
                    invalidate_cache()
                    notify("success", "Live session closed and finalized.")
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)
        else:
            st.caption("Students check in directly from their Classes tab.")
            if st.button("Start live session", type="primary", key=f"open_live_{sid}"):
                try:
                    client.post(f"/api/teachers/subjects/{sid}/live-sessions")
                    invalidate_cache()
                    notify("success", "Live session started! Students can now check in.")
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)


def _teacher_subject_attendance(client: ApiClient, subject: dict, subject_sessions: list[dict]) -> None:
    sid = str(subject["id"])
    if not subject_sessions:
        st.caption("No sessions yet for this class.")
        return

    labels = {
        f"{friendly_date(s.get('created_at'))} · {friendly_kind(s.get('kind'))} ({friendly_status_label(s.get('status'))})": str(s["id"])
        for s in subject_sessions
    }
    selected_label = st.selectbox("Session", list(labels), key=f"sess_pick_{sid}")
    details = safe_get(client, f"/api/teachers/sessions/{labels[selected_label]}")
    if not details:
        return

    rows = details.get("attendance", [])
    pending_rows = [r for r in rows if r.get("status") in {"review", "unknown"}]
    present_rows = [r for r in rows if r.get("status") == "present"]
    absent_rows = [r for r in rows if r.get("status") == "absent"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Present", len(present_rows))
    m2.metric("Needs check", len(pending_rows))
    m3.metric("Absent", len(absent_rows))

    if pending_rows:
        st.write("")
        st.markdown(f"**Needs review ({len(pending_rows)})**")
        enrolled = safe_get(client, f"/api/teachers/subjects/{sid}/students") or []
        student_labels = {f"{s['name']} ({s['email']})": str(s["student_id"]) for s in enrolled}
        for row in pending_rows:
            with st.container(key=f"review-item-{row['id']}"):
                img_col, ctrl_col = st.columns([1, 2.8], gap="medium")
                with img_col:
                    if row.get("crop_path"):
                        crop = safe_get_bytes(client, f"/api/teachers/attendance/{row['id']}/crop")
                        if crop is not None:
                            st.image(crop, width=130)
                    else:
                        st.caption("No image")
                with ctrl_col:
                    title = row.get("student_name") or "Unrecognized face"
                    st.markdown(f"**{title}** — {friendly_status_label(row.get('status'))} ({friendly_confidence(row.get('score'))})")
                    actions = {
                        "Mark present": "confirm_present",
                        "Assign to student": "assign",
                        "Keep unrecognized": "mark_unknown",
                        "Remove": "discard",
                    }
                    if row["status"] == "unknown":
                        actions.pop("Mark present")
                    a_col, s_col = st.columns(2)
                    with a_col:
                        action_label = st.selectbox("Action", list(actions), key=f"act_{row['id']}")
                    with s_col:
                        student_choice = st.selectbox(
                            "Student",
                            ["Select…"] + list(student_labels),
                            key=f"stu_{row['id']}",
                        )
                    if st.button("Apply", type="primary", key=f"save_{row['id']}"):
                        try:
                            client.post(
                                f"/api/teachers/attendance/{row['id']}/review",
                                {
                                    "action": actions[action_label],
                                    "student_id": student_labels.get(student_choice)
                                    if student_choice in student_labels
                                    else None,
                                },
                            )
                            invalidate_cache()
                            notify("success", "Attendance decision saved.")
                            st.rerun()
                        except ApiError as exc:
                            show_error(exc)

    resolved = present_rows + absent_rows
    if resolved:
        st.write("")
        table_rows = [
            [r.get("student_name") or "Unknown", status_text(r.get("status")), friendly_confidence(r.get("score"))]
            for r in resolved
        ]
        st.html(table_html(["Student", "Status", "Match"], table_rows, raw_columns={1}))

    if details.get("status") not in {"confirmed", "closed"}:
        st.write("")
        if details.get("kind") == "live":
            if st.button("Close session & mark missing absent", type="primary", key=f"fin_live_{details['id']}"):
                try:
                    client.post(f"/api/teachers/sessions/{details['id']}/close-live")
                    invalidate_cache()
                    notify("success", "Live session closed and missing students marked absent.")
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)
        else:
            if st.button("Confirm session & mark missing absent", type="primary", key=f"fin_photo_{details['id']}"):
                try:
                    client.post(f"/api/teachers/sessions/{details['id']}/confirm")
                    invalidate_cache()
                    notify("success", "Session confirmed and missing students marked absent.")
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)


def _teacher_subject_report(client: ApiClient, subject: dict) -> None:
    sid = str(subject["id"])
    report = safe_get(client, f"/api/teachers/reports/{sid}")
    if report is None:
        return
    if not report:
        st.caption("No completed sessions for this class yet.")
        return

    below_count = sum(1 for r in report if r.get("flag"))
    avg_pct = round(sum(float(r.get("percentage", 0)) for r in report) / len(report), 1)
    m1, m2, m3 = st.columns(3)
    m1.metric("Students", len(report))
    m2.metric("Average", f"{avg_pct}%")
    m3.metric("Below 75%", below_count)

    filt = st.radio(
        "Filter",
        ["All", "Below 75%", "On track"],
        horizontal=True,
        key=f"rep_filt_{sid}",
        label_visibility="collapsed",
    )
    filtered = report
    if filt == "Below 75%":
        filtered = [r for r in report if r.get("flag")]
    elif filt == "On track":
        filtered = [r for r in report if not r.get("flag")]
    filtered = sorted(filtered, key=lambda r: float(r.get("percentage", 0)))

    rows = [
        [
            r.get("student_name", ""),
            f"{r.get('present', 0)} / {r.get('confirmed_sessions', 0)}",
            rate_cell(r.get("percentage", 0)),
            status_text("below", "Below 75%") if r.get("flag") else status_text("ok", "On track"),
        ]
        for r in filtered
    ]
    st.html(table_html(["Student", "Attended", "Rate", "Standing"], rows, raw_columns={2, 3}))

    st.write("")
    csv_data = safe_get_bytes(client, f"/api/teachers/reports/{sid}/csv")
    if csv_data is not None:
        safe_name = "".join(c if c.isalnum() else "_" for c in subject.get("name", "class")).strip("_").lower()
        st.download_button(
            "Download CSV",
            data=csv_data,
            file_name=f"{safe_name or 'class'}-attendance.csv",
            mime="text/csv",
            key=f"csv_{sid}",
        )


def _teacher_subject_students(client: ApiClient, subject: dict) -> None:
    sid = str(subject["id"])
    enrolled = safe_get(client, f"/api/teachers/subjects/{sid}/students") or []
    st.caption(f"Join code: `{subject.get('code', '')}`")
    if not enrolled:
        st.caption("No students enrolled yet.")
        return
    for student in enrolled:
        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(f"**{e(student.get('name', ''))}** — {e(student.get('email', ''))}")
        with c2:
            if st.button("Remove", key=f"rm_{sid}_{student['student_id']}"):
                try:
                    client.delete(f"/api/teachers/subjects/{sid}/students/{student['student_id']}")
                    invalidate_cache()
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)


def teacher_view(client: ApiClient, user: dict) -> None:
    subjects = safe_get(client, "/api/teachers/subjects") or []
    sessions = safe_get(client, "/api/teachers/sessions") or []

    with st.sidebar:
        st.html('<p class="sidebar-title">Face Attendance</p>')
        st.html(f'<p class="sidebar-user">{e(user.get("name", ""))} · Teacher</p>')
        nav = st.radio("Menu", ["Classes", "New class"], key="teacher_nav")
        st.divider()
        if st.button("Log out", key="logout_teacher", width="stretch"):
            _clear_session()
            st.rerun()

    if nav == "New class" or not subjects:
        teacher_create_class(client)
        return

    options = {f"{s['name']} ({s['code']})": s for s in subjects}
    default_idx = 0
    saved_id = st.session_state.get("selected_subject_id")
    if saved_id:
        for idx, s in enumerate(subjects):
            if str(s["id"]) == saved_id:
                default_idx = idx
                break

    selected_label = st.selectbox("Class", list(options), index=default_idx, key="teacher_class_picker")
    subject = options[selected_label]
    sid = str(subject["id"])
    st.session_state.selected_subject_id = sid

    subject_sessions = [s for s in sessions if str(s.get("subject_id")) == sid]
    needs_review = sum(1 for s in subject_sessions if s.get("status") == "awaiting_review")

    heading(subject.get("name", "Class"), f"Join code: {subject.get('code', '')}")

    take_tab, att_tab, rep_tab, stu_tab = st.tabs(
        [
            "Take attendance",
            f"Attendance ({needs_review})" if needs_review else "Attendance",
            "Report",
            "Students",
        ]
    )
    with take_tab:
        _teacher_take_attendance(client, subject, subject_sessions)
    with att_tab:
        _teacher_subject_attendance(client, subject, subject_sessions)
    with rep_tab:
        _teacher_subject_report(client, subject)
    with stu_tab:
        _teacher_subject_students(client, subject)


# ---------------------------------------------------------------------------
# Student
# ---------------------------------------------------------------------------

@st.fragment(run_every=8)
def _student_live_status_bar(token: str | None) -> None:
    """Auto-checks for newly opened live sessions every 8s without reloading the whole page."""
    try:
        live_sessions = LocalClient(token=token).get("/api/students/live-sessions") or []
    except ApiError:
        return
    if not live_sessions:
        return
    names = ", ".join(s.get("subject_name", "Class") for s in live_sessions)
    c1, c2 = st.columns([4, 1])
    with c1:
        st.success(f"Live check-in is open right now for: **{names}**")
    with c2:
        if st.button("Open now", key="live_banner_refresh", width="stretch"):
            invalidate_cache()
            st.rerun()


def student_classes_view(client: LocalClient) -> None:
    heading("Classes")
    _student_live_status_bar(client.token)

    subjects = safe_get(client, "/api/students/subjects") or []
    records = safe_get(client, "/api/students/attendance") or []
    live_sessions = safe_get(client, "/api/students/live-sessions") or []

    with st.expander("Join a class", expanded=not subjects):
        with st.form("join_subject_form", clear_on_submit=True):
            c1, c2 = st.columns([3, 1])
            with c1:
                code = st.text_input("Join code", placeholder="CS401", key="join_code", label_visibility="collapsed")
            with c2:
                submitted = st.form_submit_button("Join", type="primary", width="stretch")
        if submitted:
            if not code.strip():
                st.error("Enter a join code.")
            else:
                try:
                    client.post("/api/students/join", {"subject_code": code.strip()})
                    invalidate_cache()
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)

    if not subjects:
        st.caption("No classes joined yet.")
        return

    live_subject_ids = {str(s.get("subject_id")) for s in live_sessions}
    tab_labels = [
        f"{s['name']} ({s['code']}) · Live" if str(s["id"]) in live_subject_ids else f"{s['name']} ({s['code']})"
        for s in subjects
    ]
    tabs = st.tabs(tab_labels)
    for tab, subject in zip(tabs, subjects):
        with tab:
            subj_name = subject.get("name", "Class")
            subj_id = str(subject.get("id"))
            subj_records = [r for r in records if r.get("subject_name") == subj_name]
            subj_live = [s for s in live_sessions if str(s.get("subject_id")) == subj_id]

            if subj_live:
                live_session_id = str(subj_live[0]["id"])
                dir_key = f"live_dir_{live_session_id}"
                direction = st.session_state.get(dir_key)
                st.info("Live check-in is open for this class.")
                if not direction:
                    if st.button("Check in with camera", type="primary", key=f"start_live_ci_{live_session_id}"):
                        try:
                            res = client.post("/api/liveness/start")
                            st.session_state[dir_key] = res["direction"]
                            st.rerun()
                        except ApiError as exc:
                            show_error(exc)
                else:
                    st.caption(f"1. Take a straight photo. 2. Turn your head toward the {direction} side.")
                    c1, c2 = st.columns(2)
                    with c1:
                        straight = st.camera_input("1. Straight photo", key=f"ci_straight_{live_session_id}")
                    with c2:
                        turned = st.camera_input(f"2. Turn {direction}", key=f"ci_turned_{live_session_id}")
                    b1, b2 = st.columns([1, 1])
                    with b1:
                        if st.button("Submit check-in", type="primary", key=f"submit_ci_{live_session_id}"):
                            if straight is None or turned is None:
                                st.error("Take both photos first.")
                            else:
                                with st.spinner("Checking…"):
                                    try:
                                        result = client.post(
                                            "/api/students/live-check-in",
                                            {
                                                "session_id": live_session_id,
                                                "straight_photo": image_to_base64(straight),
                                                "turned_photo": image_to_base64(turned),
                                            },
                                        )
                                        st.session_state.pop(dir_key, None)
                                        invalidate_cache()
                                        status = result.get("status")
                                        reason = result.get("reason") or "Check-in submitted."
                                        if result.get("passed"):
                                            notify("success", f"Face matched! {reason}")
                                        elif status == "review":
                                            notify("warning", f"Needs teacher review: {reason}")
                                        else:
                                            notify("error", f"Check-in not matched: {reason}")
                                        st.rerun()
                                    except (ApiError, ValueError) as exc:
                                        show_error(exc)
                    with b2:
                        if st.button("Cancel", key=f"cancel_ci_{live_session_id}"):
                            st.session_state.pop(dir_key, None)
                            st.rerun()
                st.write("")

            finalized = [r for r in subj_records if r.get("status") in {"present", "absent"}]
            present = sum(1 for r in finalized if r.get("status") == "present")
            missed = len(finalized) - present
            pct = round((present / len(finalized)) * 100, 1) if finalized else 0

            m1, m2, m3 = st.columns(3)
            m1.metric("Rate", f"{pct}%" if finalized else "—")
            m2.metric("Present", present)
            m3.metric("Absent", missed)
            st.write("")

            rows = [
                [
                    friendly_date(r.get("session_date")),
                    friendly_kind(r.get("method") or r.get("session_kind")),
                    status_text(r.get("status")),
                ]
                for r in subj_records
            ]
            st.html(
                table_html(
                    ["Date", "Method", "Status"],
                    rows,
                    empty_message="No attendance recorded yet.",
                    raw_columns={2},
                )
            )


def student_face_setup(client: ApiClient) -> None:
    heading("Face setup", "Add 3 to 5 clear photos with only your face visible.")
    upload_tab, camera_tab = st.tabs(["Upload photos", "Live camera"])

    with upload_tab:
        photos = st.file_uploader(
            "JPG, PNG, or WEBP",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="enrolment_photos",
        )
        if photos:
            cols = st.columns(min(len(photos), 5))
            for col, photo in zip(cols, photos):
                with col:
                    st.image(photo, width="stretch")
        if st.button("Save photos", type="primary", key="enrol_face_upload"):
            if not 3 <= len(photos or []) <= 5:
                st.error("Select 3 to 5 photos.")
            else:
                with st.spinner("Saving…"):
                    try:
                        result = client.post(
                            "/api/students/enrol",
                            {"photos": [image_to_base64(p) for p in photos]},
                        )
                        invalidate_cache()
                        st.success(f"Saved {result.get('references_saved', 0)} face photos.")
                    except (ApiError, ValueError) as exc:
                        show_error(exc)

    with camera_tab:
        captured: list[bytes] = st.session_state.setdefault("enrol_captured_photos", [])
        cam_idx: int = st.session_state.setdefault("enrol_cam_idx", 0)
        cam_open: bool = st.session_state.setdefault("enrol_cam_open", False)

        st.caption(f"Captured {len(captured)} / 5 photos (minimum 3).")

        if len(captured) < 5:
            if not cam_open:
                if st.button("Open camera", type="primary", key="enrol_open_cam"):
                    st.session_state["enrol_cam_open"] = True
                    st.rerun()
            else:
                if st.button("Close camera", key="enrol_close_cam"):
                    st.session_state["enrol_cam_open"] = False
                    st.rerun()
                shot = st.camera_input("Take a photo", key=f"enrol_cam_{cam_idx}")
                if shot is not None:
                    captured.append(shot.getvalue())
                    st.session_state["enrol_cam_idx"] = cam_idx + 1
                    if len(captured) >= 5:
                        st.session_state["enrol_cam_open"] = False
                    st.rerun()
        else:
            st.caption("Maximum of 5 photos captured.")

        if captured:
            cols = st.columns(min(len(captured), 5))
            for idx, (col, img_bytes) in enumerate(zip(cols, captured)):
                with col:
                    st.image(img_bytes, caption=f"#{idx + 1}", width="stretch")

            b1, b2 = st.columns([1, 1])
            with b1:
                if st.button("Save photos", type="primary", key="enrol_face_camera", disabled=len(captured) < 3):
                    with st.spinner("Saving…"):
                        try:
                            result = client.post(
                                "/api/students/enrol",
                                {"photos": [image_to_base64(b) for b in captured]},
                            )
                            st.session_state.pop("enrol_captured_photos", None)
                            st.session_state["enrol_cam_idx"] = cam_idx + 1
                            st.session_state["enrol_cam_open"] = False
                            invalidate_cache()
                            st.success(f"Saved {result.get('references_saved', 0)} face photos.")
                        except (ApiError, ValueError) as exc:
                            show_error(exc)
            with b2:
                if st.button("Clear photos", key="enrol_clear_camera"):
                    st.session_state.pop("enrol_captured_photos", None)
                    st.session_state["enrol_cam_idx"] = cam_idx + 1
                    st.session_state["enrol_cam_open"] = False
                    st.rerun()


def student_account(client: ApiClient) -> None:
    heading("Account")
    with st.container(key="danger-zone"):
        st.markdown("**Delete account**")
        st.write("Permanently deletes your account, face photos, enrollments, and attendance records.")
        confirmed = st.checkbox("I understand this cannot be undone.", key="remove_confirm")
        if st.button("Delete account", key="remove_account", disabled=not confirmed):
            try:
                client.delete("/api/students/me")
                _clear_session()
                st.rerun()
            except ApiError as exc:
                show_error(exc)


def student_view(client: ApiClient, user: dict) -> None:
    with st.sidebar:
        st.html('<p class="sidebar-title">Face Attendance</p>')
        st.html(f'<p class="sidebar-user">{e(user.get("name", ""))} · Student</p>')
        nav = st.radio("Menu", ["Classes", "Face setup", "Account"], key="student_nav")
        st.divider()
        if st.button("Log out", key="logout_student", width="stretch"):
            _clear_session()
            st.rerun()

    if nav == "Classes":
        student_classes_view(client)
    elif nav == "Face setup":
        student_face_setup(client)
    elif nav == "Account":
        student_account(client)


def main() -> None:
    _restore_session()
    if "token" not in st.session_state:
        login_screen()
        return

    client = new_client(st.session_state.token)
    user = st.session_state.get("user", {})
    _flush_notice()
    if user.get("role") == "teacher":
        teacher_view(client, user)
    else:
        student_view(client, user)


if __name__ == "__main__":
    main()
