// Was It There? 1단계 모바일 웹앱. 결과 형식은 docs/05-api.md(v1)를 따른다.
import {SIDES, guideSVG} from "./guides.js";

const $ = (id) => document.getElementById(id);
const API_VERSION = "1";
const MAX_UPLOAD = 2048;
const DECISIONS = {
  seen_before: "이전에도 비슷한 흔적이 보여요",
  not_seen_before: "이전 사진에서는 확인되지 않아요",
  hard_to_compare: "비교하기 어려워요",
};
const REASONS = {reflection: "반사", occlusion: "가림", blur: "흐림", out_of_frame: "범위 밖", other: "기타"};
const LABELS = {dent: "찌그러짐", scratch: "긁힘", crack: "균열", glass_shatter: "유리 파손", lamp_broken: "램프 파손", tire_flat: "타이어 공기압 저하 의심"};

const params = new URLSearchParams(location.search);
const state = {
  mode: "live",
  demoSet: null,
  server: params.get("server") || localStorage.getItem("wit.server") || "",
  side: "left",
  sides: {},
  target: null,
  zoom: 3,
  outline: true,
  history: [],
};

function emptySide() {
  return {before: null, after: null, analysis: null, status: "empty", message: "", token: 0, reviews: {}, userTargets: []};
}
function resetSides() {
  for (const s of SIDES) {
    const old = state.sides[s.id];
    if (old) for (const slot of ["before", "after"]) releasePhoto(old[slot]);
    state.sides[s.id] = emptySide();
  }
}
resetSides();

// ---------- 화면 전환 ----------
const SCREENS = ["home", "demo-pick", "capture", "result", "compare", "summary"];
function show(id, {push = true} = {}) {
  const current = SCREENS.find((s) => !$(s).hidden);
  if (push && current && current !== id) state.history.push(current);
  for (const s of SCREENS) $(s).hidden = s !== id;
  $("back").hidden = id === "home";
  window.scrollTo(0, 0);
  if (id === "capture") renderCapture();
  if (id === "result") renderResult();
  if (id === "compare") renderCompare();
  if (id === "summary") renderSummary();
}
$("back").onclick = () => show(state.history.pop() || "home", {push: false});

const serverPanel = $("server-panel");
document.addEventListener("click", (event) => {
  if (!serverPanel.contains(event.target)) serverPanel.open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && serverPanel.open) {
    serverPanel.open = false;
    serverPanel.querySelector("summary").focus();
  }
});

let toastTimer = 0;
function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
}

function setMode(mode) {
  state.mode = mode;
  $("mode-badge").hidden = mode !== "demo";
  $("mode-badge").textContent = "오프라인 시연";
}

// ---------- 사진 ----------
async function sha256(buffer) {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
async function photoFromBlob(blob, name) {
  const buffer = await blob.arrayBuffer();
  const bitmap = await createImageBitmap(blob, {imageOrientation: "from-image"});
  return {blob, name, bitmap, width: bitmap.width, height: bitmap.height, sha256: await sha256(buffer), url: URL.createObjectURL(blob)};
}
function releasePhoto(photo) {
  if (!photo) return;
  photo.bitmap?.close?.();
  if (photo.url) URL.revokeObjectURL(photo.url);
}
async function uploadBlob(photo) {
  const scale = Math.min(1, MAX_UPLOAD / Math.max(photo.width, photo.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(photo.width * scale);
  canvas.height = Math.round(photo.height * scale);
  canvas.getContext("2d").drawImage(photo.bitmap, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
}

async function setPhoto(sideId, slot, blob, name) {
  const side = state.sides[sideId];
  let photo;
  try {
    photo = await photoFromBlob(blob, name);
  } catch {
    toast("사진을 열 수 없어요. 다른 사진을 골라 주세요.");
    return;
  }
  releasePhoto(side[slot]);
  side[slot] = photo;
  side.token += 1;             // 진행 중인 요청의 응답은 버린다
  side.analysis = null;
  side.reviews = {};
  side.userTargets = [];
  side.status = side.before && side.after ? "ready" : "empty";
  side.message = "";
  renderCapture();
  if (side.before && side.after) analyze(sideId);
}

// ---------- 서버 ----------
function serverUrl() {
  return state.server.replace(/\/+$/, "");
}
async function fetchWithTimeout(url, options = {}, ms = 90000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await fetch(url, {...options, signal: controller.signal});
  } finally {
    clearTimeout(timer);
  }
}
async function analyze(sideId) {
  const side = state.sides[sideId];
  if (state.mode !== "live" || !side.before || !side.after) return;
  if (!serverUrl()) {
    side.status = "error";
    side.message = "분석 서버 주소가 없어요. 처음 화면의 ‘분석 서버 설정’에서 입력하거나 오프라인 시연을 써 주세요.";
    renderCapture();
    return;
  }
  const token = side.token;
  side.status = "busy";
  side.message = "분석 중이에요…";
  renderCapture();
  try {
    const form = new FormData();
    form.append("side", sideId);
    form.append("before", await uploadBlob(side.before), "before.jpg");
    form.append("after", await uploadBlob(side.after), "after.jpg");
    const response = await fetchWithTimeout(`${serverUrl()}/api/v1/compare`, {method: "POST", body: form});
    const data = await response.json().catch(() => null);
    if (token !== side.token) return;
    if (!data || data.version !== API_VERSION) throw new Error("응답 형식이 맞지 않아요.");
    applyAnalysis(side, data);
  } catch (error) {
    if (token !== side.token) return;
    side.status = "error";
    side.message = error.name === "AbortError" ? "서버 응답이 너무 늦어요. 잠시 후 다시 시도해 주세요." : `서버에 연결하지 못했어요. ${error.message || ""}`.trim();
  }
  renderCapture();
}
function applyAnalysis(side, data) {
  side.analysis = data;
  side.status = data.status === "ok" ? "done" : data.status === "held" ? "held" : "error";
  side.message = (data.hold_reasons || []).map((r) => r.message).join(" ") ||
    (data.status === "ok" ? `손상 후보 ${data.candidates.length}개` : "");
}

$("server-url").value = state.server;
$("server-url").onchange = () => {
  state.server = $("server-url").value.trim();
  localStorage.setItem("wit.server", state.server);
};
$("server-check").onclick = async () => {
  $("server-url").onchange();
  const status = $("server-status");
  if (!serverUrl()) { status.textContent = "주소를 입력해 주세요."; return; }
  status.textContent = "확인 중…";
  try {
    const response = await fetchWithTimeout(`${serverUrl()}/api/v1/health`, {}, 10000);
    const data = await response.json();
    status.textContent = data.ok ? `연결됨 · ${data.device || "?"}` : "서버가 준비되지 않았어요.";
  } catch {
    status.textContent = "연결하지 못했어요.";
  }
};

// ---------- 시작과 시연 ----------
$("start-live").onclick = () => {
  if (state.mode !== "live") resetSides();
  setMode("live");
  show("capture");
};
$("start-demo").onclick = async () => {
  try {
    const response = await fetch("demo/manifest.json", {cache: "no-store"});
    if (!response.ok) throw new Error();
    const manifest = await response.json();
    const list = $("demo-sets");
    list.replaceChildren();
    for (const set of manifest.sets || []) {
      const button = document.createElement("button");
      button.className = "big";
      button.textContent = set.title || set.id;
      button.onclick = () => loadDemo(set);
      list.append(button);
    }
    $("demo-note").textContent = "미리 계산한 분석 결과로 화면을 재생해요. 서버에 사진을 보내지 않아요.";
    show("demo-pick");
  } catch {
    toast("시연 데이터가 아직 없어요. web/demo/manifest.json을 확인해 주세요.");
  }
};
async function loadDemo(set) {
  resetSides();
  setMode("demo");
  state.demoSet = set;
  let missing = 0;
  await Promise.all(Object.entries(set.sides || {}).map(async ([sideId, files]) => {
    const side = state.sides[sideId];
    if (!side) return;
    try {
      const [analysis, before, after] = await Promise.all([
        fetch(`demo/${files.analysis}`).then((r) => { if (!r.ok) throw new Error(); return r.json(); }),
        fetch(`demo/${files.before}`).then((r) => { if (!r.ok) throw new Error(); return r.blob(); }),
        fetch(`demo/${files.after}`).then((r) => { if (!r.ok) throw new Error(); return r.blob(); }),
      ]);
      side.before = await photoFromBlob(before, files.before);
      side.after = await photoFromBlob(after, files.after);
      applyAnalysis(side, analysis);
    } catch {
      missing += 1;
      side.status = "error";
      side.message = "이 면의 시연 사진이나 결과 파일을 불러오지 못했어요.";
    }
  }));
  if (missing) toast("일부 시연 사진이 없어요. 공개 저장소에는 사진을 올리지 않아요.");
  state.side = SIDES.find((s) => state.sides[s.id].status !== "empty")?.id || "left";
  show("capture");
}

// ---------- 촬영 화면 ----------
const STATUS_TEXT = {empty: "미촬영", ready: "준비", busy: "분석 중", done: "완료", held: "보류", error: "오류"};
const STATUS_CLASS = {done: "done", held: "held", error: "error", busy: "busy"};

function renderCapture() {
  const tabs = $("side-tabs");
  tabs.replaceChildren();
  for (const s of SIDES) {
    const side = state.sides[s.id];
    const button = document.createElement("button");
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(s.id === state.side));
    button.innerHTML = `<span>${s.ko}</span><span class="dot ${STATUS_CLASS[side.status] || ""}">${STATUS_TEXT[side.status]}</span>`;
    button.onclick = () => { state.side = s.id; renderCapture(); };
    tabs.append(button);
  }
  const meta = SIDES.find((s) => s.id === state.side);
  const side = state.sides[state.side];
  $("side-hint").textContent = meta.hint;
  for (const slot of ["before", "after"]) {
    const thumb = $(`thumb-${slot}`);
    thumb.replaceChildren();
    if (side[slot]) {
      const img = document.createElement("img");
      img.src = side[slot].url;
      img.alt = `${meta.ko} ${slot === "before" ? "대여 전" : "반납 후"} 사진`;
      thumb.append(img);
    } else {
      thumb.innerHTML = guideSVG(state.side);
    }
  }
  const demo = state.mode === "demo";
  for (const el of document.querySelectorAll(".camera-btn, .file-btn")) el.hidden = demo;
  $("side-status").textContent = side.message || (side.status === "empty" ? "두 사진을 모두 찍으면 바로 분석해요." : "");
  $("open-result").disabled = !side.analysis;
  $("retry").hidden = !(state.mode === "live" && side.status === "error" && side.before && side.after);
}
$("open-result").onclick = () => show("result");
$("retry").onclick = () => analyze(state.side);
$("open-summary").onclick = () => show("summary");
for (const input of document.querySelectorAll('input[type="file"][data-slot]')) {
  input.onchange = () => {
    const file = input.files[0];
    input.value = "";
    if (file) setPhoto(state.side, input.dataset.slot, file, file.name);
  };
}

// ---------- 카메라 ----------
let stream = null;
let cameraSlot = null;
for (const button of document.querySelectorAll(".camera-btn")) {
  button.onclick = () => openCamera(button.dataset.slot);
}
function fallbackToFile(slot) {
  const input = document.querySelector(`input[type="file"][data-slot="${slot}"]`);
  input.setAttribute("capture", "environment");
  input.click();
  input.removeAttribute("capture");
}
async function openCamera(slot) {
  if (!navigator.mediaDevices?.getUserMedia) { fallbackToFile(slot); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: {ideal: "environment"}, width: {ideal: 1920}, height: {ideal: 1080}}, audio: false,
    });
  } catch {
    toast("카메라를 열 수 없어요. 기본 카메라로 찍어 주세요.");
    fallbackToFile(slot);
    return;
  }
  cameraSlot = slot;
  $("video").srcObject = stream;
  $("camera-guide").innerHTML = guideSVG(state.side);
  $("camera-guide").hidden = false;
  const meta = SIDES.find((s) => s.id === state.side);
  $("camera-tip").textContent = `${meta.ko} · ${slot === "before" ? "대여 전" : "반납 후"} — ${meta.hint}`;
  $("camera").hidden = false;
}
function closeCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $("video").srcObject = null;
  $("camera").hidden = true;
}
$("camera-cancel").onclick = closeCamera;
$("camera-flip").onclick = () => { $("camera-guide").hidden = !$("camera-guide").hidden; };
$("shutter").onclick = () => {
  const video = $("video");
  if (!video.videoWidth) return;
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  const sideId = state.side, slot = cameraSlot;
  closeCamera();
  canvas.toBlob((blob) => blob && setPhoto(sideId, slot, blob, `${sideId}-${slot}.jpg`), "image/jpeg", 0.92);
};

// ---------- 좌표 ----------
function applyMatrix(m, [x, y]) {
  return [m[0][0] * x + m[0][1] * y + m[0][2], m[1][0] * x + m[1][1] * y + m[1][2]];
}
function fitCanvas(canvas, aspect) {
  const width = canvas.clientWidth || canvas.parentElement.clientWidth;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round((width / aspect) * ratio);
  return canvas.getContext("2d");
}
function targetsOf(side) {
  const list = [];
  (side.analysis?.candidates || []).forEach((c, i) => list.push({id: c.id, number: i + 1, kind: "candidate", candidate: c}));
  side.userTargets.forEach((u, i) => list.push({id: u.id, number: i + 1, kind: "user", point: u.after_point}));
  return list;
}

// ---------- 결과 화면 ----------
function renderResult() {
  const side = state.sides[state.side];
  const meta = SIDES.find((s) => s.id === state.side);
  const analysis = side.analysis;
  $("result-title").textContent = `${meta.ko} 결과`;
  const banner = $("result-banner");
  banner.className = `banner ${side.status === "done" ? "ok" : side.status === "held" ? "held" : "error"}`;
  banner.textContent = side.status === "done"
    ? `두 사진의 차량 윤곽이 맞아요(윤곽 일치 ${analysis.alignment.silhouette_iou.toFixed(2)}). 후보를 눌러 대여 전 사진의 같은 위치와 비교해 보세요.`
    : side.status === "held"
      ? `비교를 보류했어요. ${side.message} 반납 사진의 후보는 참고로만 보여드려요.`
      : side.message;
  if (analysis?.dropped_outside_vehicle) banner.textContent += ` 차량 밖에서 나온 후보 ${analysis.dropped_outside_vehicle}개는 제외했어요.`;
  $("result-caption").textContent = side.status === "done"
    ? "반납 사진 · 후보를 누르거나, 비교하고 싶은 곳을 직접 누르세요"
    : "반납 사진 · 비교 보류 중이라 위치 비교는 할 수 없어요";
  drawResultCanvas(side);
  const list = $("candidate-list");
  list.replaceChildren();
  const targets = targetsOf(side);
  if (!targets.length) {
    const li = document.createElement("li");
    li.className = "card";
    li.textContent = side.status === "done" ? "손상 후보가 없어요. 직접 확인하고 싶은 곳을 사진에서 눌러 보세요." : "표시할 후보가 없어요.";
    list.append(li);
  }
  for (const t of targets) {
    const li = document.createElement("li");
    li.className = "card";
    const review = side.reviews[t.id];
    const title = t.kind === "candidate" ? (t.candidate.label_ko || LABELS[t.candidate.label] || t.candidate.label) : "직접 지정한 위치";
    const detail = t.kind === "candidate" ? `점수 ${t.candidate.score.toFixed(2)} · 확률 아님` : "내가 누른 곳";
    li.innerHTML = `<span class="badge ${t.kind === "user" ? "user" : ""}">${t.kind === "user" ? "U" + t.number : t.number}</span>
      <div><b>${title}</b><small>${detail}</small></div>`;
    if (review) {
      const tag = document.createElement("span");
      tag.className = `tag ${review.decision === "hard_to_compare" ? "warn" : ""}`;
      tag.textContent = review.decision === "hard_to_compare" ? `보류 · ${REASONS[review.reason] || ""}` : DECISIONS[review.decision].slice(0, 9) + "…";
      li.append(tag);
    }
    if (side.status === "done") {
      const button = document.createElement("button");
      button.textContent = "비교";
      button.onclick = () => { state.target = t.id; state.zoom = 3; show("compare"); };
      li.append(button);
    }
    list.append(li);
  }
}
function drawResultCanvas(side) {
  const canvas = $("result-canvas");
  const photo = side.after;
  if (!photo) return;
  const ctx = fitCanvas(canvas, photo.width / photo.height);
  const W = canvas.width, H = canvas.height;
  ctx.drawImage(photo.bitmap, 0, 0, W, H);
  const ratio = window.devicePixelRatio || 1;
  for (const t of targetsOf(side)) {
    if (t.kind === "candidate") {
      const poly = t.candidate.after.polygon?.length ? t.candidate.after.polygon : boxPolygon(t.candidate.after.bbox);
      ctx.beginPath();
      poly.forEach(([x, y], i) => (i ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)));
      ctx.closePath();
      ctx.lineWidth = 3 * ratio;
      ctx.strokeStyle = "#ff7a1a";
      ctx.fillStyle = "rgba(255,122,26,.22)";
      ctx.fill();
      ctx.stroke();
      const [x0, y0] = t.candidate.after.bbox;
      label(ctx, String(t.number), x0 * W, y0 * H, "#ff7a1a");
    } else {
      const [x, y] = t.point;
      ctx.beginPath();
      ctx.arc(x * W, y * H, 9 * ratio, 0, Math.PI * 2);
      ctx.lineWidth = 3 * ratio;
      ctx.strokeStyle = "#2f6fed";
      ctx.stroke();
      label(ctx, "U" + t.number, x * W + 10 * ratio, y * H - 10 * ratio, "#2f6fed");
    }
  }
}
function boxPolygon([x0, y0, x1, y1]) {
  return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
}
function label(ctx, text, x, y, color) {
  const ratio = window.devicePixelRatio || 1;
  ctx.font = `700 ${13 * ratio}px system-ui, sans-serif`;
  const w = ctx.measureText(text).width + 10 * ratio, h = 20 * ratio;
  ctx.fillStyle = color;
  ctx.fillRect(x, Math.max(0, y - h), w, h);
  ctx.fillStyle = "#fff";
  ctx.fillText(text, x + 5 * ratio, Math.max(h, y) - 5 * ratio);
}
$("result-canvas").onclick = (event) => {
  const side = state.sides[state.side];
  if (side.status !== "done") return;
  const rect = event.currentTarget.getBoundingClientRect();
  const point = [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height];
  // 기존 후보 안을 누르면 그 후보를 연다
  const hit = (side.analysis.candidates || []).find((c) => {
    const [x0, y0, x1, y1] = c.after.bbox;
    return point[0] >= x0 && point[0] <= x1 && point[1] >= y0 && point[1] <= y1;
  });
  if (hit) { state.target = hit.id; }
  else {
    const id = `u${side.userTargets.length + 1}`;
    side.userTargets.push({id, after_point: point});
    state.target = id;
  }
  state.zoom = 3;
  show("compare");
};
$("result-recapture").onclick = () => show("capture");
$("result-summary").onclick = () => show("summary");

// ---------- 비교 화면 ----------
function currentTarget() {
  return targetsOf(state.sides[state.side]).find((t) => t.id === state.target);
}
function hatch(ctx) {
  const tile = document.createElement("canvas");
  tile.width = tile.height = 12;
  const t = tile.getContext("2d");
  t.fillStyle = "#26332f";
  t.fillRect(0, 0, 12, 12);
  t.strokeStyle = "#4b5c57";
  t.lineWidth = 2;
  t.beginPath(); t.moveTo(0, 12); t.lineTo(12, 0); t.stroke();
  return ctx.createPattern(tile, "repeat");
}
// 사진의 정규화 좌표 영역 [x0,y0,x1,y1]을 캔버스 전체에 그린다. 사진 밖은 빗금으로 남긴다.
function drawRegion(canvas, photo, region) {
  const ctx = fitCanvas(canvas, 1);
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = hatch(ctx);
  ctx.fillRect(0, 0, W, H);
  const [rx0, ry0, rx1, ry1] = region;
  const px = (v) => v * photo.width, py = (v) => v * photo.height;
  const sx0 = Math.max(0, px(rx0)), sy0 = Math.max(0, py(ry0));
  const sx1 = Math.min(photo.width, px(rx1)), sy1 = Math.min(photo.height, py(ry1));
  if (sx1 > sx0 && sy1 > sy0) {
    const scaleX = W / (px(rx1) - px(rx0)), scaleY = H / (py(ry1) - py(ry0));
    ctx.drawImage(photo.bitmap, sx0, sy0, sx1 - sx0, sy1 - sy0,
      (sx0 - px(rx0)) * scaleX, (sy0 - py(ry0)) * scaleY, (sx1 - sx0) * scaleX, (sy1 - sy0) * scaleY);
  }
  const fullyInside = px(rx0) >= 0 && py(ry0) >= 0 && px(rx1) <= photo.width && py(ry1) <= photo.height;
  return {ctx, W, H, toCanvas: ([x, y]) => [((x - rx0) / (rx1 - rx0)) * W, ((y - ry0) / (ry1 - ry0)) * H], fullyInside};
}
function strokePolygon(view, poly, color, dashed) {
  const {ctx} = view;
  const ratio = window.devicePixelRatio || 1;
  ctx.save();
  ctx.beginPath();
  poly.map(view.toCanvas).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.lineWidth = 2.5 * ratio;
  ctx.strokeStyle = color;
  if (dashed) ctx.setLineDash([8 * ratio, 6 * ratio]);
  ctx.stroke();
  ctx.restore();
}
function renderCompare() {
  const side = state.sides[state.side];
  const target = currentTarget();
  if (!target || side.status !== "done") { show("result", {push: false}); return; }
  const meta = SIDES.find((s) => s.id === state.side);
  const m = side.analysis.alignment.after_to_before;
  const after = side.after, before = side.before;
  // 반납 사진에서 볼 정사각형 영역(픽셀 기준 정사각형)
  let cx, cy, sizePx;
  if (target.kind === "candidate") {
    const [x0, y0, x1, y1] = target.candidate.after.bbox;
    cx = (x0 + x1) / 2; cy = (y0 + y1) / 2;
    sizePx = Math.max((x1 - x0) * after.width, (y1 - y0) * after.height) * state.zoom;
  } else {
    [cx, cy] = target.point;
    sizePx = 0.06 * Math.min(after.width, after.height) * state.zoom;
  }
  sizePx = Math.max(sizePx, 0.08 * Math.min(after.width, after.height));
  const hw = sizePx / 2 / after.width, hh = sizePx / 2 / after.height;
  const afterRegion = [cx - hw, cy - hh, cx + hw, cy + hh];
  // 같은 영역을 대여 전 사진 좌표로 옮긴다
  const corners = boxPolygon(afterRegion).map((p) => applyMatrix(m, p));
  const xs = corners.map((p) => p[0]), ys = corners.map((p) => p[1]);
  const beforeRegion = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];

  const afterView = drawRegion($("after-canvas"), after, afterRegion);
  const beforeView = drawRegion($("before-canvas"), before, beforeRegion);
  if (state.outline) {
    const poly = target.kind === "candidate"
      ? (target.candidate.after.polygon?.length ? target.candidate.after.polygon : boxPolygon(target.candidate.after.bbox))
      : circle(target.point, 0.012);
    const color = target.kind === "candidate" ? "#ff7a1a" : "#2f6fed";
    strokePolygon(afterView, poly, color, false);
    strokePolygon(beforeView, poly.map((p) => applyMatrix(m, p)), color, true);
  }
  const name = target.kind === "candidate" ? `후보 ${target.number} · ${target.candidate.label_ko || LABELS[target.candidate.label] || ""}` : `직접 지정 U${target.number}`;
  $("compare-title").textContent = `${meta.ko} · ${name}`;
  const outside = !beforeView.fullyInside || (target.kind === "candidate" && target.candidate.before && target.candidate.before.inside === false);
  $("compare-note").textContent = outside
    ? "대여 전 사진에서 이 위치의 일부가 사진 밖이에요(빗금). 보이지 않는 부분은 ‘없었다’는 근거가 되지 않아요."
    : "점선은 차량 윤곽으로 옮긴 같은 위치예요. 윤곽 맞추기는 대략적이라 주변 모양을 직접 확인하세요. 반사나 가림이 있으면 ‘비교하기 어려워요’를 고르세요.";
  const review = side.reviews[target.id];
  for (const radio of document.querySelectorAll('input[name="decision"]')) radio.checked = review?.decision === radio.value;
  $("reason").value = review?.reason || (outside ? "out_of_frame" : "reflection");
  $("memo").value = review?.note || "";
  $("reason-field").hidden = review?.decision !== "hard_to_compare";
  $("toggle-outline").setAttribute("aria-pressed", String(state.outline));
}
function circle([x, y], r) {
  return Array.from({length: 24}, (_, i) => [x + r * Math.cos((i / 24) * Math.PI * 2), y + r * Math.sin((i / 24) * Math.PI * 2)]);
}
$("zoom-in").onclick = () => { state.zoom = Math.max(1.4, state.zoom / 1.4); renderCompare(); };
$("zoom-out").onclick = () => { state.zoom = Math.min(10, state.zoom * 1.4); renderCompare(); };
$("toggle-outline").onclick = () => { state.outline = !state.outline; renderCompare(); };
for (const radio of document.querySelectorAll('input[name="decision"]')) {
  radio.onchange = () => { $("reason-field").hidden = radio.value !== "hard_to_compare"; };
}
$("save-review").onclick = () => {
  const choice = document.querySelector('input[name="decision"]:checked');
  if (!choice) { toast("확인 결과를 하나 골라 주세요."); return; }
  const side = state.sides[state.side];
  const review = {decision: choice.value, note: $("memo").value.trim()};
  if (choice.value === "hard_to_compare") review.reason = $("reason").value;
  side.reviews[state.target] = review;
  toast("저장했어요.");
  show(state.history.pop() || "result", {push: false});
};
window.addEventListener("resize", () => {
  if (!$("result").hidden) drawResultCanvas(state.sides[state.side]);
  if (!$("compare").hidden) renderCompare();
});

// ---------- 요약과 저장 ----------
function renderSummary() {
  const box = $("summary-cards");
  box.replaceChildren();
  for (const s of SIDES) {
    const side = state.sides[s.id];
    const card = document.createElement("article");
    card.className = "card summary-card";
    const targets = targetsOf(side);
    const reviewed = targets.filter((t) => side.reviews[t.id]).length;
    const items = [];
    if (side.status === "empty") items.push(side.before || side.after ? "사진 한 장이 더 필요해요" : "아직 찍지 않았어요");
    if (side.status === "done") items.push(`손상 후보 ${side.analysis.candidates.length}개 · 직접 지정 ${side.userTargets.length}곳 · 확인 ${reviewed}/${targets.length}`);
    if (side.status === "held" || side.status === "error") items.push(side.message || "비교를 보류했어요");
    for (const t of targets) {
      const r = side.reviews[t.id];
      if (!r) continue;
      const name = t.kind === "candidate" ? `후보 ${t.number}` : `U${t.number}`;
      items.push(`${name}: ${DECISIONS[r.decision]}${r.reason ? ` (${REASONS[r.reason]})` : ""}`);
    }
    card.innerHTML = `<h3><span>${s.ko}</span><span class="dot ${STATUS_CLASS[side.status] || ""}">${STATUS_TEXT[side.status]}</span></h3><ul>${items.map((i) => `<li></li>`).join("")}</ul>`;
    card.querySelectorAll("li").forEach((li, i) => { li.textContent = items[i]; });
    card.onclick = () => { state.side = s.id; show(side.analysis ? "result" : "capture"); };
    box.append(card);
  }
}
function buildRecord() {
  const sides = {};
  for (const s of SIDES) {
    const side = state.sides[s.id];
    if (!side.before && !side.after) { sides[s.id] = null; continue; }
    sides[s.id] = {
      before_sha256: side.before?.sha256 || null,
      after_sha256: side.after?.sha256 || null,
      analysis: side.analysis,
      reviews: targetsOf(side).filter((t) => side.reviews[t.id]).map((t) => ({
        target: t.kind === "candidate" ? t.id : {after_point: t.point},
        ...side.reviews[t.id],
      })),
    };
  }
  return {record_version: "1", created_at: new Date().toISOString(), mode: state.mode, demo_set: state.demoSet?.id || null, sides};
}
$("download").onclick = () => {
  const blob = new Blob([JSON.stringify(buildRecord(), null, 2)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `was-it-there-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "")}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$("restart").onclick = () => {
  resetSides();
  setMode("live");
  state.history = [];
  show("home", {push: false});
};

show("home", {push: false});
