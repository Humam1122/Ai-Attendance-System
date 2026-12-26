const state = {
  token: null,
  user: null,
  sessions: [],
  selectedSession: null,
  stream: null,
  direction: null,
  straightPhoto: null,
  turnedPhoto: null,
};

const byId = (id) => document.getElementById(id);

function setMessage(id, text, kind = "info") {
  const element = byId(id);
  element.textContent = text || "";
  element.className = `message ${kind}`;
}

function setStatus(id, text, kind = "neutral") {
  const element = byId(id);
  element.textContent = text;
  element.className = `status ${kind}`;
}

function statusKind(status) {
  const value = String(status || "neutral");
  if (["present", "open"].includes(value)) return "present";
  if (["review", "awaiting_review", "unknown"].includes(value)) return "review";
  if (["absent", "fail"].includes(value)) return "absent";
  return "neutral";
}

function statusLabel(status) {
  return String(status || "unknown").replaceAll("_", " ");
}

function formatDate(value) {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString();
}

function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

async function api(path, options = {}) {
  const headers = { Accept: "application/json", ...(options.headers || {}) };
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  const response = await fetch(path, {
    method: options.method || "GET",
    headers,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && path !== "/api/auth/login") {
      logout();
    }
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

function showLogin() {
  byId("loginPanel").classList.remove("hidden");
  byId("appPanel").classList.add("hidden");
  byId("logoutButton").classList.add("hidden");
}

function showApp() {
  byId("loginPanel").classList.add("hidden");
  byId("appPanel").classList.remove("hidden");
  byId("logoutButton").classList.remove("hidden");
  byId("welcomeName").textContent = `Welcome, ${state.user?.name || "student"}`;
}

async function login(event) {
  event.preventDefault();
  setMessage("loginMessage", "Signing in…", "info");
  try {
    const result = await api("/api/auth/login", {
      method: "POST",
      body: {
        role: "student",
        email: byId("email").value,
        password: byId("password").value,
      },
    });
    state.token = result.access_token;
    state.user = result.user;
    sessionStorage.setItem("faceAttendanceToken", state.token);
    byId("loginForm").reset();
    setMessage("loginMessage", "", "info");
    showApp();
    await loadSessions();
  } catch (error) {
    setMessage("loginMessage", error.message, "error");
  }
}

function logout() {
  stopCamera();
  state.token = null;
  state.user = null;
  state.sessions = [];
  state.selectedSession = null;
  sessionStorage.removeItem("faceAttendanceToken");
  showLogin();
}

function renderSessions() {
  const list = byId("sessionList");
  list.replaceChildren();
  byId("sessionCount").textContent = `${state.sessions.length} available`;
  if (!state.sessions.length) {
    list.append(makeElement("p", "empty", "No sessions are open right now. Ask your teacher to open one."));
    return;
  }
  state.sessions.forEach((session) => {
    const card = makeElement("button", "session-card");
    card.type = "button";
    const top = makeElement("div", "session-card-top");
    top.append(
      makeElement("span", "eyebrow", session.kind === "live" ? "Live session" : "Class-photo session"),
      makeElement("span", `status ${statusKind(session.status)}`, statusLabel(session.status)),
    );
    card.append(
      top,
      makeElement("h3", "", session.subject_name),
      makeElement("p", "", `Opened ${formatDate(session.created_at)}`),
    );
    card.addEventListener("click", () => selectSession(session));
    list.append(card);
  });
}

async function loadSessions() {
  byId("sessionList").replaceChildren(makeElement("p", "empty", "Loading sessions…"));
  try {
    state.sessions = await api("/api/students/live-sessions");
    renderSessions();
  } catch (error) {
    byId("sessionList").replaceChildren(makeElement("p", "empty", error.message));
  }
}

function resetCapture() {
  state.direction = null;
  state.straightPhoto = null;
  state.turnedPhoto = null;
  byId("straightPreview").removeAttribute("src");
  byId("turnedPreview").removeAttribute("src");
  byId("capturedPreviews").classList.add("hidden");
  byId("captureStraight").disabled = !state.stream;
  byId("captureTurned").disabled = true;
  byId("checkIn").disabled = true;
}

async function selectSession(session) {
  stopCamera();
  state.selectedSession = session;
  resetCapture();
  byId("cameraPanel").classList.remove("hidden");
  byId("cameraTitle").textContent = `Check in · ${session.subject_name}`;
  byId("selectedSession").textContent = `${session.kind === "live" ? "Live session" : "Class-photo session"} · ${statusLabel(session.status)} · ${formatDate(session.created_at)}`;
  document.querySelectorAll(".session-card").forEach((card) => card.classList.remove("selected"));
  setMessage("cameraMessage", "Start the camera when you are ready.", "info");
  await startCamera();
}

async function startCamera() {
  if (!state.selectedSession) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    setMessage("cameraMessage", "This browser does not support camera access. Try a current browser on HTTPS.", "error");
    return;
  }
  try {
    if (state.stream) stopCamera();
    setMessage("cameraMessage", "Requesting camera access…", "info");
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    });
    byId("video").srcObject = state.stream;
    await byId("video").play();
    byId("cameraPlaceholder").classList.add("hidden");
    setStatus("cameraStatus", "Camera on", "present");
    byId("startCamera").disabled = true;
    byId("stopCamera").disabled = false;
    byId("captureStraight").disabled = true;
    if (!state.direction || !state.straightPhoto) {
      const liveness = await api("/api/liveness/start", { method: "POST" });
      state.direction = liveness.direction;
    }
    byId("captureStraight").disabled = false;
    setMessage("cameraMessage", `Camera ready. Capture the straight photo, then turn toward the ${state.direction} side of the photo.`, "success");
  } catch (error) {
    stopCamera();
    resetCapture();
    setMessage("cameraMessage", `Camera or liveness check could not start: ${error.message}`, "error");
    setStatus("cameraStatus", "Camera off", "neutral");
  }
}

function captureFrame() {
  const video = byId("video");
  if (!video.videoWidth || !video.videoHeight) throw new Error("Wait for the camera preview to load.");
  const width = Math.min(640, video.videoWidth);
  const height = Math.round(width * (video.videoHeight / video.videoWidth));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").drawImage(video, 0, 0, width, height);
  return canvas.toDataURL("image/jpeg", 0.85).split(",")[1];
}

async function captureStraight() {
  byId("captureStraight").disabled = true;
  try {
    if (!state.direction) {
      const liveness = await api("/api/liveness/start", { method: "POST" });
      state.direction = liveness.direction;
    }
    state.straightPhoto = captureFrame();
    byId("straightPreview").src = `data:image/jpeg;base64,${state.straightPhoto}`;
    byId("capturedPreviews").classList.remove("hidden");
    byId("captureStraight").disabled = true;
    byId("captureTurned").disabled = false;
    setMessage("cameraMessage", `Straight photo captured. Now turn toward the ${state.direction} side of the photo.`, "info");
  } catch (error) {
    byId("captureStraight").disabled = !state.stream;
    setMessage("cameraMessage", error.message, "error");
  }
}

function captureTurned() {
  try {
    state.turnedPhoto = captureFrame();
    byId("turnedPreview").src = `data:image/jpeg;base64,${state.turnedPhoto}`;
    byId("captureTurned").disabled = true;
    byId("checkIn").disabled = false;
    setMessage("cameraMessage", "Both photos are ready. Submit your attendance check-in.", "success");
  } catch (error) {
    setMessage("cameraMessage", error.message, "error");
  }
}

async function checkIn() {
  if (!state.selectedSession || !state.straightPhoto || !state.turnedPhoto) return;
  byId("checkIn").disabled = true;
  setMessage("cameraMessage", "Checking your face and attendance…", "info");
  try {
    const result = await api("/api/students/live-check-in", {
      method: "POST",
      body: {
        session_id: state.selectedSession.id,
        straight_photo: state.straightPhoto,
        turned_photo: state.turnedPhoto,
      },
    });
    const kind = result.status === "present" ? "present" : result.status === "fail" ? "absent" : "review";
    setStatus("cameraStatus", statusLabel(result.status), kind);
    setMessage("cameraMessage", result.reason, kind === "present" ? "success" : kind === "absent" ? "error" : "review");
    if (result.status === "fail") {
      resetCapture();
      byId("captureStraight").disabled = !state.stream;
    } else {
      stopCamera();
      if (result.status === "present") {
        state.selectedSession = null;
        state.direction = null;
        state.straightPhoto = null;
        state.turnedPhoto = null;
        byId("cameraPanel").classList.add("hidden");
        byId("capturedPreviews").classList.add("hidden");
        byId("straightPreview").removeAttribute("src");
        byId("turnedPreview").removeAttribute("src");
      }
      loadSessions();
    }
  } catch (error) {
    resetCapture();
    byId("captureStraight").disabled = !state.stream;
    setMessage("cameraMessage", `${error.message} You can retake both photos.`, "error");
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }
  byId("video").srcObject = null;
  byId("cameraPlaceholder").classList.remove("hidden");
  setStatus("cameraStatus", "Camera off", "neutral");
  byId("startCamera").disabled = !state.selectedSession;
  byId("stopCamera").disabled = true;
  byId("captureStraight").disabled = true;
  byId("captureTurned").disabled = true;
  byId("checkIn").disabled = true;
}

async function restoreSession() {
  const token = sessionStorage.getItem("faceAttendanceToken");
  if (!token) {
    showLogin();
    return;
  }
  state.token = token;
  try {
    state.user = await api("/api/auth/me");
    if (state.user?.role !== "student") {
      logout();
      return;
    }
    showApp();
    await loadSessions();
  } catch (error) {
    logout();
  }
}

byId("loginForm").addEventListener("submit", login);
byId("logoutButton").addEventListener("click", logout);
byId("refreshButton").addEventListener("click", loadSessions);
byId("startCamera").addEventListener("click", startCamera);
byId("captureStraight").addEventListener("click", captureStraight);
byId("captureTurned").addEventListener("click", captureTurned);
byId("checkIn").addEventListener("click", checkIn);
byId("stopCamera").addEventListener("click", stopCamera);
window.addEventListener("beforeunload", stopCamera);
restoreSession();
