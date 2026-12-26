# AI Face Attendance System

A student portfolio attendance app with a **Streamlit** dashboard, a **FastAPI/Uvicorn** API, OpenCV **YuNet + SFace** face pipelines, and **Supabase** storage.

The required data flow is:

```text
Streamlit dashboard  →  FastAPI API  →  OpenCV face pipelines  →  Supabase
```

Streamlit never connects to Supabase directly. The API is the only component that receives the Supabase service-role key and JWT secret. Students can also open a FastAPI-served browser-camera page for live check-in; that page uses the browser's `getUserMedia` API and sends only the two captured photos to the API. No JavaScript or Python library was added for the camera.

## Included features

- Teacher login, subject creation, class-photo upload, unsure-match review, session confirmation, reports, and CSV export.
- Student registration with explicit consent, 3–5 photo enrolment, subject joining, liveness checks, personal attendance history, and account/embedding removal.
- Two attendance workflows:
  - **Class-photo matching:** a teacher uploads a class photo and the API compares detected faces only with students enrolled in that subject.
  - **Teacher-opened live sessions:** a teacher opens a live session and enrolled students check in through the browser camera page.
- Present, teacher-review, unknown, and absent states are always shown as words as well as with colours.
- Reports calculate percentages from confirmed/closed sessions and flag values below 75%.
- YuNet detection, five-landmark checks, SFace embeddings, normalized cosine matching, multiple enrolment references per student, batched OpenCV DNN inference, and a single-face fallback.
- bcrypt password hashes, PyJWT bearer tokens, role checks on every protected API route, and teacher ownership checks.
- Unit tests, Docker configuration, Render configuration, and Streamlit Community Cloud setup instructions.

The liveness feature is a portfolio-project identity check using landmarks and same-person comparisons. It is **not** a certified presentation-attack detector or production-grade anti-spoofing system.

## Project layout

```text
.
├── .streamlit/config.toml       Light Streamlit theme
├── .gitignore                   Keeps secrets and model binaries out of Git
├── .dockerignore
├── README.md
├── requirements.txt             UI dependencies for Streamlit Community Cloud
├── requirements-dev.txt         Local API + UI + pytest installation
├── docker-compose.yml           Local API container
├── render.yaml                  Render Docker web-service blueprint
├── api/
│   ├── .env.example             Secret and threshold placeholders
│   ├── Dockerfile               Python 3.11 API image; includes the live page
│   ├── requirements.txt         API dependencies
│   ├── app/
│   │   ├── config.py            Central thresholds and environment overrides
│   │   ├── db.py                Standard-library Supabase REST client
│   │   ├── security.py          bcrypt and JWT helpers
│   │   ├── auth_service.py      Registration and login
│   │   ├── face_matching.py     YuNet, SFace, alignment, and landmarks
│   │   ├── attendance_service.py Subjects, enrolment, sessions, review, reports
│   │   ├── liveness_service.py  Straight/turned photo identity check
│   │   ├── live_service.py      Live liveness + attendance coordination
│   │   ├── schemas.py           API request models
│   │   └── main.py              FastAPI routes and role checks
│   ├── live/
│   │   ├── index.html           Browser camera page
│   │   ├── live.js              getUserMedia and two-photo check-in flow
│   │   └── live.css             Light camera-page styling
│   ├── models/                  Downloaded ONNX files go here
│   └── tests/                   Unit tests with fake database/models
├── ui/
│   ├── app.py                   Streamlit teacher/student screens
│   ├── api_client.py            Authenticated API client
│   ├── components.py            Escaped cards, status labels, and report tables
│   ├── styles.css               Extra light CSS loaded with st.html
│   └── .env.example             API_URL placeholder
├── database/schema.sql          Supabase tables, constraints, indexes, and RLS
└── scripts/
    ├── download_models.py       Official OpenCV model downloader
    └── create_teacher.py        Creates the first teacher account
```

## 1. Prerequisites

- Python **3.11 on Windows**: https://www.python.org/downloads/
- A Supabase account and project: https://supabase.com/dashboard
- Docker Desktop only if you want to run the API in Docker: https://www.docker.com/products/docker-desktop/
- A camera and browser permission for the student live page.
- For deployment: a Render account (https://render.com/) and a Streamlit Community Cloud account (https://streamlit.io/cloud).

## 2. Create the Supabase database

1. Create a Supabase project.
2. Open **SQL Editor** and run the complete contents of `database/schema.sql`.
3. Open **Project Settings > API** and copy:
   - **Project URL** into `SUPABASE_URL`.
   - **service_role** key into `SUPABASE_SERVICE_ROLE_KEY`.

The schema creates `teachers`, `students`, `face_embeddings`, `subjects`, `enrollments`, `sessions`, and `attendance`. It also includes upgrade statements for earlier versions, multiple enrolment references per student, live/class-photo session kinds, attendance methods, indexes, and RLS. No anon/authenticated policies are created; direct database access is blocked and the API uses the service role with its own role checks.

Supabase documentation: https://supabase.com/docs/guides/getting-started

## 3. Download the OpenCV models

From the project root in Windows PowerShell:

```powershell
py -3.11 scripts/download_models.py --output api/models
```

The script downloads these official OpenCV Zoo files through their media endpoints:

- YuNet: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- SFace: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface

Expected files:

```text
api/models/face_detection_yunet_2023mar.onnx
api/models/face_recognition_sface_2021dec.onnx
```

The model files are ignored by Git. Use the downloader script rather than copying `raw.githubusercontent.com` URLs manually: those URLs can return Git LFS pointer text instead of the ONNX binary. The Docker build downloads the real models automatically, so the first Docker/Render build needs internet access.

OpenCV's face tutorial and published SFace same-identity guidance: https://docs.opencv.org/4.13.0/d0/dd4/tutorial_dnn_face.html

## 4. Install the Python environment

From the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

In Command Prompt, activate with `.venv\Scripts\activate.bat` instead of the PowerShell command.

`requirements-dev.txt` installs the API packages, UI packages, and pytest. The root `requirements.txt` contains only UI dependencies so Streamlit Community Cloud does not need to install the API's OpenCV/FastAPI stack. Supabase and UI-to-API HTTP calls use Python's standard `urllib` library; no `requests`, `httpx`, `supabase-py`, `python-dotenv`, or `python-multipart` dependency is required.

## 5. Fill in the secret placeholders

From the project root:

```powershell
copy api\.env.example api\.env
copy ui\.env.example ui\.env
```

Edit `api/.env`:

```text
SUPABASE_URL=your_supabase_project_url_here
SUPABASE_SERVICE_ROLE_KEY=your_supabase_service_role_key_here
JWT_SECRET=replace_with_a_long_random_secret
PRESENT_THRESHOLD=0.363
REVIEW_THRESHOLD=0.25
MATCH_MARGIN=0.05
LIVENESS_MINUTES=10
MAX_IMAGE_BYTES=8388608
```

Replace all three secret placeholders. Generate a long JWT secret with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Optional centralized settings in `api/app/config.py` can be overridden with environment variables: `MODEL_DIR`, `TEMP_DIR`, `DETECTION_MAX_SIZE`, `YUNET_SCORE_THRESHOLD`, `YUNET_NMS_THRESHOLD`, `SFACE_BATCH_SIZE`, `MIN_FACE_SIZE`, and `MAX_DETECTED_FACES`.

Edit `ui/.env` for local development:

```text
API_URL=http://localhost:8000
```

For a deployed UI, use the public HTTPS URL of the Render API instead. The UI needs only `API_URL`; it does not need Supabase keys or `JWT_SECRET`.

`.env` files are ignored by `.gitignore`.

## 6. Create the first teacher

Student registration is available in the UI. Teacher registration is deliberately not public; create the first teacher from a terminal:

```powershell
python scripts/create_teacher.py --name "Your Name" --email teacher@example.com
```

The script prompts for a password without displaying it. Use the same email and password in the teacher login screen.

## 7. Run locally on Windows

Run the API in one terminal from the project root:

```powershell
python -m uvicorn api.app.main:app --reload --port 8000
```

Alternatively, run it from the `api` directory with `python -m uvicorn app.main:app --reload --port 8000`.

Run the UI in another terminal from the project root:

```powershell
python -m streamlit run ui/app.py
```

Open the local Streamlit URL printed in the terminal, normally `http://localhost:8501`.

Open the student camera page at **http://localhost:8000/live** after signing in as a student. Browsers generally allow camera access on localhost; deployed camera pages must use HTTPS.

Run the tests from the project root:

```powershell
python -m pytest
```

The tests use fake database and face-model objects, so they do not require real student photos or a live Supabase project.

## 8. Normal use

### Student

1. Register with consent and log in.
2. Open **Enrolment** and upload 3–5 photos. Each photo must contain exactly one face.
3. Open **Subjects**, enter the teacher's subject code, and join.
4. For a simple identity check, open **Liveness**, start a check, take a straight photo, then turn toward the requested side of the photo and take a second photo.
5. For live attendance, open **Live camera** (or go directly to `/live`), sign in, choose an open teacher-created live session, allow camera access, capture the straight photo, turn as requested, and submit.
6. Open **Attendance** to see personal records.

A failed liveness check does not create attendance. An unsure live match is saved for teacher review. Missing students become absent only when the teacher closes/confirms the session.

### Teacher

1. Log in with the account created by `scripts/create_teacher.py`.
2. Open **Overview** to create subjects or **Class photo** to create a subject and upload a class photo.
3. In **Class photo**, select the subject and process the photo. Review rows marked `review` or `unknown` in **Review**.
4. Confirm a likely match, assign a face to an enrolled student, mark it unknown, or discard it. Temporary review crops are deleted after a successful review/discard or after 24 hours.
5. Confirm the class-photo session. Enrolled students without a resolved row are marked `absent` only after this confirmation.
6. In **Live sessions**, open a live session and share the API's `/live` URL with enrolled students. Review any live matches and close the session when finished; closing marks missing students absent.
7. Open **Reports** to see percentages and the `Below 75%` flag, or download CSV.

## 9. API route map

Public routes are limited to health, registration, login, and the static camera page assets. Every protected API route requires a bearer token and a role check.

- **Authentication:** `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`.
- **Teacher subjects:** `POST/GET /api/teachers/subjects`, `GET /api/teachers/subjects/{subject_id}/students`, and `DELETE /api/teachers/subjects/{subject_id}/students/{student_id}`.
- **Teacher class-photo attendance:** `POST /api/teachers/subjects/{subject_id}/sessions`, `GET /api/teachers/sessions`, `GET /api/teachers/sessions/{session_id}`, `POST /api/teachers/attendance/{attendance_id}/review`, `POST /api/teachers/sessions/{session_id}/confirm`, and `GET /api/teachers/attendance/{attendance_id}/crop`.
- **Teacher live attendance:** `POST /api/teachers/subjects/{subject_id}/live-sessions` and `POST /api/teachers/sessions/{session_id}/close-live`.
- **Teacher reports:** `GET /api/teachers/reports/{subject_id}` and `GET /api/teachers/reports/{subject_id}/csv`.
- **Student:** `POST /api/students/enrol`, `GET /api/students/subjects`, `POST /api/students/join`, `GET /api/students/attendance`, and `DELETE /api/students/me`.
- **Student live attendance:** `GET /api/students/live-sessions` and `POST /api/students/live-check-in`.
- **Liveness:** `POST /api/liveness/start` and `POST /api/liveness/submit`.
- **Static camera page:** `GET /live`, `GET /live.js`, and `GET /live.css`.

Images are sent as base64 JSON strings. This keeps the API readable without adding a multipart upload package.

## 10. Docker

After copying and editing `api/.env`:

```powershell
docker compose up --build
```

Or build and run manually:

```powershell
docker build -f api/Dockerfile -t face-attendance-api .
docker run --env-file api/.env -p 8000:8000 face-attendance-api
```

The image binds Uvicorn to `0.0.0.0:8000`, includes `api/live`, installs the two system libraries needed by `opencv-python` on Debian slim, and downloads the models during the build.

For persistent temporary review crops in a local Docker volume:

```powershell
docker volume create face-crops
docker run --env-file api/.env -p 8000:8000 -v face-crops:/tmp/face-crops face-attendance-api
```

Render documentation for Docker deployment: https://render.com/docs/deploy-docker

## 11. Deploy on Render and Streamlit Community Cloud

### API on Render

1. Push this repository to GitHub.
2. In Render, choose **New > Blueprint** and select `render.yaml`, or create a Docker web service manually.
3. Use Dockerfile path `api/Dockerfile` and Docker context `.`.
4. Fill in `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and `JWT_SECRET`. The blueprint marks them `sync: false` so they are requested rather than committed.
5. The health check is `/api/health`.

Render Blueprint reference: https://render.com/docs/blueprint-spec

### UI on Streamlit Community Cloud

1. Create a new app from the same GitHub repository.
2. Set the entrypoint to `ui/app.py` and select Python 3.11.
3. Use the root `requirements.txt` for UI dependencies.
4. Keep `.streamlit/config.toml` at the repository root; Community Cloud recognizes the root configuration file.
5. Add the Streamlit secret `API_URL` with the public Render API URL, for example `https://your-api.onrender.com`.

The browser camera page is served by the Render API, so its public URL will be `https://your-api.onrender.com/live`. The UI secret contains only `API_URL`; Supabase keys and the JWT secret remain on the API.

Streamlit deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app
Streamlit dependency/config reference: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies

## 12. Matching thresholds and performance

All matching thresholds and pipeline defaults are in `api/app/config.py`, with environment overrides in `api/.env`.

- `PRESENT_THRESHOLD=0.363` starts at OpenCV's published SFace cosine-similarity value.
- `REVIEW_THRESHOLD=0.25` is deliberately lower. Scores between the two values go to teacher review; scores below it are unknown.
- `MATCH_MARGIN=0.05` sends close second-student matches to review instead of automatically marking present.
- Each enrolment photo produces a separate reference. Matching uses each student's best reference and compares only against students enrolled in the selected subject.
- Detection is resized to a bounded image size, low-confidence/small faces are filtered, and SFace inference uses OpenCV DNN batches with a single-face fallback.

Tune both thresholds with your own consented test photos. The starting values are not a validated accuracy benchmark for your camera, lighting, or class-photo quality.

## 13. Privacy and security behavior

- Class photos, enrolment photos, and liveness photos are processed in memory and are not saved as daily photo files.
- Only an unsure `review` or `unknown` face crop is written temporarily. It is deleted when reviewed or discarded and expired after 24 hours.
- The hourly cleanup task runs when Supabase is configured; session listing and crop access also perform cleanup/expiry checks.
- Removing a student account deletes that student's face embeddings, enrollments, attendance rows, temporary crops, and account row.
- Removing a student from one subject only removes that enrollment; it does not delete the student's account or embeddings for other subjects.
- Every protected API route checks the teacher or student role. Teacher routes also check subject/session ownership.
- Passwords are hashed with bcrypt. Login tokens expire after 12 hours.
- The service-role key and JWT secret remain on the API. The UI receives only `API_URL`.

## 14. Six build steps and file guide

1. **Face matching:** `api/app/face_matching.py`, `api/app/config.py`, and `api/tests/test_face_matching.py` detect faces, align them, create embeddings, and test matching rules.
2. **Database and API:** `database/schema.sql`, `api/app/db.py`, `security.py`, `auth_service.py`, and `main.py` add storage, passwords, tokens, and role-checked routes.
3. **Screens:** `ui/app.py`, `ui/api_client.py`, `ui/components.py`, `ui/styles.css`, and `.streamlit/config.toml` add the styled teacher and student screens and light theme.
4. **Review and reports:** `attendance_service.py` adds session matching, multi-reference matching, review actions, absent marking, percentages, and CSV; `test_attendance_review.py` tests the flow.
5. **Liveness and live camera:** `liveness_service.py`, `live_service.py`, `api/live/`, and their tests add direction selection, landmark checks, same-person checks, and browser-camera attendance.
6. **Tests and deployment:** `api/tests/`, `scripts/`, `api/Dockerfile`, `docker-compose.yml`, `render.yaml`, and this README add test and deployment support.

## 15. Manual verification checklist

After the automated tests, use your own consented photos to verify the real pipeline:

1. Register a student, enrol 3–5 photos, and confirm one reference per photo is stored.
2. Create a subject as the teacher and join it with the student account.
3. Process a class photo containing the student and one unknown face.
4. Review/assign or discard the unknown crop, then confirm the session.
5. Check that unmatched enrolled students become `absent` and that the report/CSV percentages match the confirmed rows.
6. Open a teacher-created live session, use `/live` as the student, and verify straight/turned capture and the check-in result.
7. Verify that a failed liveness check creates no attendance and that an unsure match requires teacher review.
8. Close the live session and verify missing students become absent only after teacher action.
9. Remove the student account and verify that embeddings and temporary crops are gone.
10. Tune `PRESENT_THRESHOLD`, `REVIEW_THRESHOLD`, and `MATCH_MARGIN` only after testing enough real photos.

Current automated verification in the development sandbox: **34 tests passed**, API compilation/import succeeded, teacher review and student liveness screens rendered with mocked API data without exceptions, Uvicorn served the health and camera-page assets successfully, and the real ONNX sample smoke test passed. Live Supabase, a real browser camera, Docker, and Render deployment have not been tested here because those credentials/services are not available in the sandbox.

## 16. Troubleshooting

- **Model not found:** run `py -3.11 scripts/download_models.py --output api/models`.
- **Supabase placeholder error:** edit `api/.env`; do not commit the real values.
- **UI cannot reach API:** check `API_URL` in `ui/.env` and make sure the API is running.
- **Camera does not open:** allow camera permission in the browser. Deployed apps must use HTTPS; localhost is allowed for local development.
- **No live sessions shown:** the teacher must open a live session for your subject, and you must be enrolled in that subject.
- **Face not detected:** use a clear, well-lit photo with one face for enrolment/liveness, or several visible faces for a class photo.
- **Review crop expired:** process the class photo again or ask the teacher to review again; temporary crops are intentionally short-lived.
