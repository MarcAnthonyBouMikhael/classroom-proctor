"use strict";

const $ = id => document.getElementById(id);
const canvas = $("overlay"), context = canvas.getContext("2d"), video = $("replay");
let state = null, requestBusy = false, error = "", sliding = false;
let newest = null, selectedSession = "", selectedFlag = "", flags = [], listKey = "", loadedClip = "";
let streamed = false, activeCamera = null;

function element(tag, text, className) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (className) n.className = className;
  return n;
}

function stamp(t) {
  const h = Math.round(100 * Math.max(0, t || 0)), s = Math.floor(h / 100);
  const pad = n => String(n).padStart(2, "0");
  return pad(Math.floor(s / 60)) + ":" + pad(s % 60) + "." + pad(h % 100);
}

async function api(path, config) {
  const response = await fetch("/api" + path, config);
  if (!response.ok) {
    const info = await response.json().catch(() => ({}));
    throw Error(typeof info.detail === "string" ? info.detail : "The monitor could not complete that action.");
  }
  return response.json();
}

async function action(path, body, method = "POST") {
  if (requestBusy) return;
  requestBusy = true; error = "";
  controls();
  const config = {method};
  if (body !== undefined) {
    config.body = JSON.stringify(body);
    config.headers = {"Content-Type": "application/json"};
  }
  try { await api(path, config); await refresh(); }
  catch (problem) { error = problem.message; }
  finally { requestBusy = false; controls(); }
}

function controls() {
  const idle = state && !state.activity && !requestBusy;
  const running = state?.activity === "monitoring";
  const real = state?.preview != null && (state.source === "recording" || state.source === "camera");
  const seats = state?.roster || [], seat = seats.find(s => s.id === +$("seat").value);
  const enable = (id, yes) => { $(id).disabled = !yes; };
  for (const id of ["camera-list", "camera-device", "recording"]) enable(id, idle);
  enable("camera", idle && $("camera-device").value);
  enable("scan", idle && real);
  enable("forward", idle && real && !!seats.length);
  enable("seat", idle && real && !!seats.length);
  enable("exclude", idle && real && seat);
  enable("start", idle && real && !!seats.length);
  enable("close", idle && state.source);
  enable("stop", !requestBusy && (running || ["scan", "forward"].includes(state?.activity)));
  for (const id of ["position", "timestamp", "seek", "rotation"]) enable(id, idle && state.source === "recording");
  $("seek-bar").hidden = state?.source !== "recording";
  $("rotation").value = String(state?.rotation ?? 0);
  $("activity").textContent = running ? "Monitoring" : state?.activity ? "Working" : state?.source ? "Ready" : "Idle";
  $("activity").classList.toggle("live", running);
  const message = error || state?.message || "Connecting to the local monitor…";
  if ($("message").textContent !== message) $("message").textContent = message;
  $("message").classList.toggle("error", Boolean(error));
}

function line(points, color, dash) {
  if (points.length < 2) return;
  context.strokeStyle = color;
  context.setLineDash(dash);
  context.beginPath();
  context.moveTo(...points[0]);
  for (const p of points.slice(1)) context.lineTo(...p);
  context.stroke();
  context.setLineDash([]);
}

function dot(p, r, color) {
  context.fillStyle = color;
  context.beginPath();
  context.arc(p[0], p[1], r, 0, Math.PI * 2);
  context.fill();
}

function draw() {
  context.clearRect(0, 0, canvas.width, canvas.height);
  const scale = canvas.width / Math.max(1, canvas.getBoundingClientRect().width);
  context.font = "650 " + (14 * scale) + "px system-ui";
  context.lineWidth = 2 * scale;
  const observations = new Map((state?.observations || []).map(o => [o.id, o]));
  for (const seat of state?.roster || []) {
    const o = observations.get(seat.id);
    const box = o?.face || (!observations.size && state.activity !== "monitoring" ? seat.anchor : null);
    if (!box) continue;
    const [x, y, w, h] = box;
    const shade = o?.flagged ? "#ffce75" : "#77efb8";
    context.strokeStyle = shade;
    context.strokeRect(x, y, w, h);
    context.fillStyle = "#143137";
    context.fillRect(x, Math.max(0, y - 20 * scale), Math.max(31 * scale, context.measureText("S" + seat.id).width + 9 * scale), 20 * scale);
    context.fillStyle = shade;
    context.fillText("S" + seat.id, x + 4 * scale, Math.max(15 * scale, y - 4 * scale));
    for (const [side, arm] of Object.entries(o?.arms || {})) {
      const color = side === "left" ? "#fff0a0" : "#8ad2ff";
      line(arm.trail, color, [3 * scale, 4 * scale]);
      line([arm.shoulder, arm.elbow, arm.end], color, []);
      for (const point of [arm.shoulder, arm.elbow, arm.end]) dot(point, 2.9 * scale, color);
    }
    for (const iris of o?.irises || []) dot(iris, Math.min(.035 * w, 2 * scale), "#a3ff9f");
  }
}

function roster() {
  const ids = state.roster.map(s => s.id).join(",");
  if (ids !== $("seat").dataset.ids) {
    const previous = $("seat").value;
    const options = state.roster.map(s => { const opt = element("option", "S" + s.id); opt.value = s.id; return opt; });
    if (!options.length) options.push(element("option", "Choose seat"));
    $("seat").replaceChildren(...options);
    $("seat").dataset.ids = ids;
    if (state.roster.some(s => String(s.id) === previous)) $("seat").value = previous;
  }
  const obs = new Map(state.observations.map(o => [o.id, o]));
  const rows = state.roster.map(s => {
    const o = obs.get(s.id), c = o?.counts, row = element("tr");
    const arm = side => (o?.arm_status?.[side] || "Starts with monitoring") +
      (o?.arms?.[side]?.moving && o.arm_status[side] === "In view" ? " · moving" : "");
    const head = o?.head || (s.forward ? "Forward ready" : "Capture forward gaze");
    const posture = o?.face === null ? "Face unavailable" : o?.lean ? "Leaning " + o.lean + " · " + head : head;
    const values = ["S" + s.id, posture,
      o?.eyes || (s.gaze ? "Gaze ready" : s.forward ? "Reference unavailable" : "Capture forward gaze"),
      arm("left"), arm("right")];
    for (const value of values) row.append(element("td", value));
    const coverage = element("td", c ? c.face + "/" + c.samples + " face · " + c.eyes_usable + " eyes" : "—");
    if (c) {
      coverage.title = c.head + " head · " + c.eyes_visible + " both eyes visible · " +
        c.left_arm + " left arm · " + c.right_arm + " right arm";
    }
    row.append(coverage);
    return row;
  });
  if (!rows.length) {
    const row = element("tr"), td = element("td", "Scan faces to populate the roster.");
    td.colSpan = 6; row.append(td); rows.push(row);
  }
  $("roster").replaceChildren(...rows);
}

async function refresh() {
  state = await api("/state");
  if (state.session && newest !== state.session) {
    newest = state.session;
    chooseSession(newest);
  }
  const [w, h] = state.size;
  if (w !== canvas.width || h !== canvas.height) {
    canvas.width = w; canvas.height = h; $("preview").style.aspectRatio = w + " / " + h;
  }
  const visible = state.preview !== null;
  $("placeholder").hidden = visible; $("picture").hidden = !visible;
  if (visible && !streamed) {
    streamed = true; $("picture").src = "/api/view";
  } else if (!visible && streamed) {
    streamed = false; $("picture").removeAttribute("src");
  }
  $("source-label").textContent = state.source ? state.label + " · " + w + " × " + h : "";
  $("clock").textContent = stamp(state.t);
  if (!sliding && document.activeElement !== $("timestamp")) {
    $("position").max = $("timestamp").max = state.duration;
    $("position").value = state.t; $("timestamp").value = state.t.toFixed(2);
  }
  const stats = state.stats;
  $("visibility").textContent = stats.samples
    ? state.observations.filter(o => o.face).length + "/" + state.roster.length + " faces visible" : state.roster.length + " seats";
  $("rate").textContent = stats.source_hz == null ? "— samples/s" : stats.source_hz.toFixed(1) + " samples/s";
  $("latency").textContent = stats.p95_ms == null ? "— ms p95 inference" : stats.p95_ms.toFixed(1) + " ms p95 inference";
  $("gap").textContent = stats.max_gap_s >= .75 ? "Longest gap " + stats.max_gap_s.toFixed(2) + " s" : "";
  draw(); roster(); controls();
}

function chooseSession(id) {
  if (id === selectedSession) return;
  selectedSession = id; selectedFlag = ""; flags = [];
  $("sessions").value = id;
  renderFlags(); openFlag();
  if (id) reviewRefresh().catch(() => {});
}

function renderFlags() {
  $("flag-count").textContent = selectedSession ? flags.length + " flags · " + flags.filter(f => f.decision === "Unreviewed").length + " unreviewed" : "No session selected";
  $("exports").hidden = !selectedSession;
  $("csv").href = "/api/sessions/" + selectedSession + "/flags.csv";
  const key = JSON.stringify([selectedSession, selectedFlag, ...flags.map(f => [f.id, f.clip_state, f.decision])]);
  if (listKey === key) return;
  listKey = key;
  const rows = flags.slice().reverse().map(f => {
    const li = element("li"), button = element("button"), label = element("span", undefined, "flag-name");
    button.type = "button";
    button.setAttribute("aria-current", String(f.id === selectedFlag));
    label.append(element("span", f.reason), element("span", f.decision + (f.clip_state === "pending" ? " · replay processing" : ""), "muted"));
    button.append(element("span", "S" + f.seat, "flag-seat"), label, element("time", stamp(f.trigger)));
    button.onclick = () => { selectedFlag = f.id; renderFlags(); openFlag(true); };
    li.append(button);
    return li;
  });
  if (!rows.length) rows.push(element("li", selectedSession ? "No flags in this session." : "Flags appear here when a movement rule is met.", "muted"));
  $("flags").replaceChildren(...rows);
}

function openFlag(reset = false) {
  const f = flags.find(e => e.id === selectedFlag);
  $("event").hidden = !f;
  if (!f) {
    if (loadedClip) { video.pause(); video.removeAttribute("src"); video.load(); }
    loadedClip = "";
    return;
  }
  $("event-title").textContent = "S" + f.seat + " · " + f.reason;
  $("event-detail").textContent = f.detail;
  if (reset) {
    $("decision").value = f.decision; $("note").value = f.note; $("review-status").textContent = "";
  }
  const ready = f.clip_state === "ready";
  for (const id of ["jump", "replay", "download"]) $(id).hidden = !ready;
  if (ready) {
    const url = "/api/replays/" + f.id + ".mp4";
    if (loadedClip !== f.id) { loadedClip = f.id; video.src = url; }
    $("download").href = url + "?download=true";
    $("replay-info").textContent = "Source " + stamp(f.clip_start) + "–" + stamp(f.clip_end) + " · Flag at " + stamp(f.trigger) + (f.partial ? " · shortened context" : "");
  } else {
    if (loadedClip) { video.pause(); video.removeAttribute("src"); video.load(); loadedClip = ""; }
    $("replay-info").textContent = f.clip_state === "pending" ? "Collecting and encoding replay…" : f.clip_error || "Replay unavailable.";
  }
}

async function reviewRefresh() {
  const id = selectedSession;
  if (!id) return;
  const session = await api("/sessions/" + id);
  if (selectedSession !== id) return;
  flags = session.events; renderFlags(); openFlag();
}

async function refreshSessions() {
  const sessions = await api("/sessions"), dropdown = $("sessions");
  if (!selectedSession && sessions.length) chooseSession(sessions[0].id);
  const key = sessions.map(s => s.id).join(",");
  if (key !== dropdown.dataset.ids) {
    dropdown.dataset.ids = key;
    const placeholder = element("option", "Select a session"); placeholder.value = "";
    dropdown.replaceChildren(placeholder, ...sessions.map(s => {
      const date = new Date(s.created).toLocaleString(undefined, {month: "short", day: "numeric", hour: "numeric", minute: "2-digit"});
      const opt = element("option", s.label + " · " + date); opt.value = s.id; return opt;
    }));
  }
  dropdown.value = selectedSession;
  await reviewRefresh();
}

function cameraAccess() {
  if (!navigator.mediaDevices?.getUserMedia) throw Error("Open the local address in Chrome or Edge to use the camera.");
  return navigator.mediaDevices;
}

function visibleCameras(devices) {
  return devices.filter(device => device.kind === "videoinput" && device.deviceId && device.label);
}

async function findCameras() {
  if (requestBusy) return;
  requestBusy = true; error = ""; controls();
  let temporary;
  try {
    const media = cameraAccess();
    let devices = visibleCameras(await media.enumerateDevices());
    if (!devices.length) {
      temporary = await media.getUserMedia({video: true, audio: false});
      devices = visibleCameras(await media.enumerateDevices());
    }
    const picker = $("camera-device"), previous = picker.value;
    const options = [new Option("Choose a device", "")];
    for (const device of devices) options.push(new Option(device.label, device.deviceId));
    picker.replaceChildren(...options);
    if (devices.some(device => device.deviceId === previous)) picker.value = previous;
    else if (devices.length === 1) picker.value = devices[0].deviceId;
    if (!devices.length) error = "No cameras found. Start the DroidCam desktop client and click Find cameras again.";
  } catch (problem) {
    error = problem.name === "NotAllowedError"
      ? "Allow camera access for the local page in your browser, then click Find cameras again."
      : "Could not list cameras. " + problem.message;
  } finally {
    temporary?.getTracks().forEach(track => track.stop());
    requestBusy = false; controls();
  }
}

function releaseCamera() {
  const capture = activeCamera;
  activeCamera = null;
  if (capture) {
    clearTimeout(capture.timer);
    capture.stream.getTracks().forEach(track => track.stop());
    capture.video.srcObject = null;
  }
}

async function sendCameraFrame(capture) {
  const began = performance.now();
  if (capture !== activeCamera) return;
  try {
    const v = capture.video;
    const frameNumber = v.getVideoPlaybackQuality?.().totalVideoFrames || 0;
    if (v.readyState >= 2 && (!frameNumber || frameNumber !== capture.lastFrame)) {
      capture.lastFrame = frameNumber;
      capture.context.drawImage(v, 0, 0, capture.canvas.width, capture.canvas.height);
      const blob = await new Promise(resolve => capture.canvas.toBlob(resolve, "image/jpeg", .90));
      if (capture !== activeCamera) return;
      if (!blob) throw Error("The browser could not encode this camera frame.");
      const response = await fetch("/api/camera/browser/" + capture.key + "/frame", {
        method: "POST", headers: {"Content-Type": "image/jpeg"}, body: blob
      });
      if (capture !== activeCamera) return;
      if (response.status === 410) { releaseCamera(); return; }
      if (!response.ok) throw Error("The local monitor could not receive frames from " + capture.label + ".");
    }
    capture.timer = setTimeout(() => sendCameraFrame(capture), Math.max(4, 66.7 - (performance.now() - began)));
  } catch (problem) {
    if (capture !== activeCamera) return;
    releaseCamera();
    error = problem.message;
    controls();
  }
}

async function openSelectedCamera() {
  const picker = $("camera-device"), device = picker.value;
  if (!device || requestBusy) return;
  requestBusy = true; error = ""; controls();
  let stream;
  const name = picker.selectedOptions[0].textContent;
  try {
    if (activeCamera?.device === device) releaseCamera();
    stream = await cameraAccess().getUserMedia({audio: false, video: {
      deviceId: {exact: device}, width: {ideal: 1920}, height: {ideal: 1080}, frameRate: {ideal: 30}
    }});
    const track = stream.getVideoTracks()[0], confirmed = track.getSettings().deviceId;
    if (confirmed && confirmed !== device) throw Error("The browser returned a different camera.");
    const sourceVideo = document.createElement("video");
    sourceVideo.srcObject = stream;
    sourceVideo.playsInline = true;
    sourceVideo.muted = true;
    let timeout;
    try {
      await Promise.race([sourceVideo.play(),
        new Promise((_, reject) => { timeout = setTimeout(() => reject(Error("The camera sent no video.")), 8000); })]);
    } finally {
      clearTimeout(timeout);
    }
    const [width, height] = [sourceVideo.videoWidth, sourceVideo.videoHeight];
    if (!width || !height) throw Error("The camera sent no video.");
    const localCanvas = document.createElement("canvas");
    const scale = Math.min(1, 1920 / width, 1080 / height);
    localCanvas.width = Math.max(1, Math.floor(width * scale)); localCanvas.height = Math.max(1, Math.floor(height * scale));
    const label = (track.label || name).slice(0, 180);
    const {key} = await api("/camera/browser", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({label})});
    releaseCamera();
    const capture = {key, label, device, stream, video: sourceVideo, canvas: localCanvas, context: localCanvas.getContext("2d")};
    activeCamera = capture;
    track.addEventListener("ended", () => {
      if (capture !== activeCamera) return;
      releaseCamera(); error = label + " disconnected. Start the camera source and reopen it."; controls();
    });
    await sendCameraFrame(capture);
    await refresh();
  } catch (problem) {
    if (activeCamera?.stream === stream) releaseCamera();
    stream?.getTracks().forEach(track => track.stop());
    error = "Could not open " + name + ". " + problem.message;
  } finally {
    requestBusy = false; controls();
  }
}

$("camera-list").onclick = findCameras;
$("camera-device").onchange = controls;
$("camera").onclick = openSelectedCamera;
window.addEventListener("pagehide", releaseCamera);
$("rotation").onchange = () => action("/recording/rotation", {degrees: Number($("rotation").value)});
$("recording").onclick = () => $("file").click();
$("file").onchange = async () => {
  const file = $("file").files[0];
  $("file").value = "";
  if (!file) return;
  requestBusy = true; error = ""; controls();
  try {
    await api("/recording", {method: "POST", body: file, headers: {"X-Source-Name": encodeURIComponent(file.name)}});
    await refresh();
  } catch (problem) { error = problem.message; }
  finally { requestBusy = false; controls(); }
};
for (const id of ["start", "stop", "close"]) $(id).onclick = () => action("/control/" + id);
for (const id of ["scan", "forward"]) $(id).onclick = () => action("/reference/" + id);
$("seat").onchange = controls;
$("exclude").onclick = () => action("/exclude/" + $("seat").value);
window.addEventListener("resize", draw);
$("position").oninput = () => { sliding = true; $("timestamp").value = $("position").value; };
$("position").onchange = async () => { await action("/seek", {t: +$("position").value}); sliding = false; };
$("seek").onclick = () => action("/seek", {t: +$("timestamp").value});
$("timestamp").onkeydown = e => { if (e.key === "Enter") $("seek").click(); };
$("sessions").onchange = () => chooseSession($("sessions").value);
$("save").onclick = async () => {
  const id = selectedFlag;
  $("save").disabled = true;
  try {
    await api("/flags/" + id, {method: "PATCH", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({decision: $("decision").value, note: $("note").value})});
    if (selectedFlag === id) $("review-status").textContent = "Review saved";
    await reviewRefresh();
  } catch (problem) { $("review-status").textContent = problem.message; }
  finally { $("save").disabled = false; }
};
$("jump").onclick = () => {
  const flag = flags.find(f => f.id === selectedFlag);
  if (flag && Number.isFinite(video.duration)) video.currentTime = Math.max(0, Math.min(video.duration, flag.trigger - flag.clip_start));
};
$("picture").onerror = () => { if (streamed) { streamed = false; $("picture").removeAttribute("src"); } };

async function tick() {
  try { await refresh(); }
  catch { if (!requestBusy) $("message").textContent = "Waiting for the local program. Keep its console window open."; }
  setTimeout(tick, 215);
}
async function reviewTick() {
  try { await refreshSessions(); } catch {}
  setTimeout(reviewTick, 900);
}
controls(); renderFlags(); tick(); reviewTick();
