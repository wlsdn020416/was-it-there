// Was It There? 1단계 모바일 웹앱. 결과 형식은 docs/05-api.md(v1)를 따른다.
import {SIDES, guideSVG} from "./guides.js";
import {buildReportPNG} from "./report.js";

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
// 배포 서버는 웹앱과 분석 서버를 같은 주소(/ 와 /api)로 연다.
// 로컬 개발처럼 포트가 다를 때만 ?server=로 지정한다.
const SERVER = (params.get("server") || location.origin).replace(/\/+$/, "");

// 차량 윤곽(bbox) 가로/세로 비율. 측면은 길고 전·후면은 정사각형에 가깝다. docs/reports/16-street.md 측정값 참고.
const SIDE_MIN_RATIO = 1.7;

const state = {
  flow: "register",            // register: 출발 전 등록, return: 반납
  registration: null,          // IndexedDB에 저장된 출발 전 사진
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

// ---------- 휴대폰 저장소(IndexedDB) ----------
// 출발 전 사진은 서버가 아니라 이 휴대폰에만 둔다. 한 번에 한 건만 보관한다.
const DB_NAME = "was-it-there", STORE = "registration", KEY = "current";
function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function dbRequest(mode, fn) {
  const db = await openDB();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = fn(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(req?.result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}
const loadRegistration = () => dbRequest("readonly", (s) => s.get(KEY)).catch(() => null);
const saveRegistration = (value) => dbRequest("readwrite", (s) => s.put(value, KEY));
const deleteRegistration = () => dbRequest("readwrite", (s) => s.delete(KEY));

function formatTime(iso) {
  const d = new Date(iso);
  return `${d.getMonth() + 1}월 ${d.getDate()}일 ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}
let confirmDelete = false;
function renderHome() {
  const reg = state.registration;
  confirmDelete = false;
  $("home-registered").hidden = !reg;
  if (reg) $("home-registered").textContent = `${formatTime(reg.created_at)}에 출발 전 사진 ${Object.keys(reg.sides).length}장을 등록했어요`;
  $("start-main").querySelector("span").textContent = reg ? "반납 사진 찍기" : "출발 전 사진 등록";
  $("start-sub").hidden = !reg;
  $("start-sub").textContent = "등록 삭제";
}

// ---------- 화면 전환 ----------
const SCREENS = ["home", "capture", "result", "compare", "summary"];
function show(id, {push = true} = {}) {
  const current = SCREENS.find((s) => !$(s).hidden);
  if (push && current && current !== id) state.history.push(current);
  for (const s of SCREENS) $(s).hidden = s !== id;
  $("toast").hidden = true;
  $("back").hidden = id === "home";
  window.scrollTo(0, 0);
  if (id === "home") renderHome();
  if (id === "capture") renderCapture();
  if (id === "result") renderResult();
  if (id === "compare") renderCompare(true);
  if (id === "summary") renderSummary();
}
$("back").onclick = () => show(state.history.pop() || "home", {push: false});

let toastTimer = 0;
function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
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
  side.check = null;
  if (state.flow === "register") {
    advanceSide(sideId);
    renderCapture();
    checkPhoto(sideId, photo);
    return;
  }
  renderCapture();
  if (side.before && side.after) analyze(sideId);
}
// 다음에 찍을 면으로 넘어간다
function advanceSide(sideId) {
  const slot = phaseSlot();
  const next = SIDES.find((s) => !state.sides[s.id][slot]);
  if (next && sideId === state.side) state.side = next.id;
}
const phaseSlot = () => (state.flow === "register" ? "before" : "after");

// ---------- 서버 ----------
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
  if (!side.before || !side.after) return;
  const token = side.token;
  side.status = "busy";
  side.message = "분석 중이에요…";
  renderCapture();
  try {
    const form = new FormData();
    form.append("side", sideId);
    form.append("before", await uploadBlob(side.before), "before.jpg");
    form.append("after", await uploadBlob(side.after), "after.jpg");
    const response = await fetchWithTimeout(`${SERVER}/api/v1/compare`, {method: "POST", body: form});
    const data = await response.json().catch(() => null);
    if (token !== side.token) return;
    if (!data || data.version !== API_VERSION) throw new Error("응답 형식이 맞지 않아요.");
    applyAnalysis(side, data);
  } catch (error) {
    if (token !== side.token) return;
    side.status = "error";
    side.message = error.name === "AbortError" ? "서버 응답이 너무 늦어요. 잠시 후 다시 시도해 주세요." : "분석 서버에 연결하지 못했어요. 잠시 후 다시 분석해 주세요.";
  }
  // 출발 전 사진이 있는 면의 분석이 모두 끝나면 전체 결과로 넘어간다
  const pending = SIDES.some((s) => {
    const x = state.sides[s.id];
    return x.before && !["done", "held", "error"].includes(x.status);
  });
  if (!pending && !$("capture").hidden && $("camera").hidden && $("redact").hidden) {
    show("summary");
    return;
  }
  if (!$("capture").hidden) renderCapture();
}
// ---------- 방향 검사 ----------
// 고른 면과 사진 속 차량 모양이 맞는지 본다. 측면과 전·후면만 구분하고, 좌·우나 앞·뒤는 구분하지 못한다.
function vehicleRatio(vehicle, photo) {
  if (!vehicle?.found || !vehicle.bbox || !photo) return null;
  const [x0, y0, x1, y1] = vehicle.bbox;
  const h = (y1 - y0) * photo.height;
  return h > 0 ? ((x1 - x0) * photo.width) / h : null;
}
function orientationWarning(sideId, ratio) {
  if (ratio == null) return "";
  const isSide = sideId === "left" || sideId === "right";
  if (isSide && ratio < SIDE_MIN_RATIO) return "옆면이 아니라 앞이나 뒤에서 찍은 사진 같아요.";
  if (!isSide && ratio >= SIDE_MIN_RATIO) return "앞이나 뒤가 아니라 옆면을 찍은 사진 같아요.";
  return "";
}
function analysisWarnings(sideId, side) {
  const v = side.analysis?.vehicle;
  if (!v) return [];
  const out = [];
  const before = orientationWarning(sideId, vehicleRatio(v.before, side.before));
  const after = orientationWarning(sideId, vehicleRatio(v.after, side.after));
  if (before) out.push(`출발 전 사진: ${before}`);
  if (after) out.push(`반납 사진: ${after}`);
  return out;
}
// 등록 사진 확인: 차량 분리만 하는 /api/v1/check로 차가 잘 보이는지와 방향을 본다. 서버는 사진을 저장하지 않는다.
async function checkPhoto(sideId, photo) {
  const side = state.sides[sideId];
  const token = side.token;
  side.check = {state: "busy", message: "차량이 잘 보이는지 확인하고 있어요…"};
  renderCapture();
  try {
    const form = new FormData();
    form.append("side", sideId);
    form.append("photo", await uploadBlob(photo), "photo.jpg");
    const response = await fetchWithTimeout(`${SERVER}/api/v1/check`, {method: "POST", body: form}, 30000);
    const data = await response.json();
    if (token !== side.token) return;
    if (!response.ok || data.version !== API_VERSION) throw new Error();
    const message = (data.hold_reasons || []).map((r) => r.message).join(" ");
    side.check = data.status === "ok" ? {state: "done", message: "차량이 잘 보여요."} : {state: "warn", message};
  } catch {
    if (token !== side.token) return;
    side.check = null;   // 확인을 못 해도 등록은 할 수 있다
  }
  if (!$("capture").hidden) renderCapture();
}

function applyAnalysis(side, data) {
  side.analysis = data;
  side.status = data.status === "ok" ? "done" : data.status === "held" ? "held" : "error";
  side.message = (data.hold_reasons || []).map((r) => r.message).join(" ") ||
    (data.status === "ok" ? `손상 후보 ${data.candidates.length}개` +
      (data.existing_candidates?.length ? ` · 기존 ${data.existing_candidates.length}개 제외` : "") : "");
}

// ---------- 시작 ----------
function startRegister() {
  resetSides();
  state.flow = "register";
  state.side = "left";
  show("capture");
}
async function startReturn() {
  resetSides();
  state.flow = "return";
  const reg = state.registration;
  for (const s of SIDES) {
    const saved = reg.sides[s.id];
    if (saved) state.sides[s.id].before = await photoFromBlob(saved.blob, saved.name);
  }
  state.side = "left";
  show("capture");
}
$("start-main").onclick = () => (state.registration ? startReturn() : startRegister());
$("start-sub").onclick = async () => {
  if (!confirmDelete) {
    confirmDelete = true;
    $("start-sub").textContent = "한 번 더 누르면 삭제";
    return;
  }
  await deleteRegistration().catch(() => {});
  state.registration = null;
  renderHome();
  toast("등록한 사진을 지웠어요.");
};

// ---------- 촬영 화면 ----------
const STATUS_TEXT = {empty: "미촬영", ready: "준비", busy: "분석 중", done: "완료", held: "보류", error: "오류"};
const STATUS_CLASS = {done: "done", held: "held", error: "error", busy: "busy"};

function tabState(side) {
  if (state.flow === "register") {
    if (!side.before) return {text: "미촬영", cls: ""};
    if (side.check?.state === "warn") return {text: "확인 필요", cls: "held"};
    return {text: "촬영함", cls: "done"};
  }
  if (!side.before) return {text: "사진 없음", cls: ""};
  if (!side.after) return {text: "미촬영", cls: ""};
  return {text: STATUS_TEXT[side.status], cls: STATUS_CLASS[side.status] || ""};
}
function setThumb(el, photo, sideId, alt) {
  el.replaceChildren();
  if (photo) {
    const img = document.createElement("img");
    img.src = photo.url;
    img.alt = alt;
    el.append(img);
  } else {
    el.innerHTML = guideSVG(sideId);
  }
}
function renderCapture() {
  const register = state.flow === "register";
  const slot = phaseSlot();
  const taken = SIDES.filter((s) => state.sides[s.id][slot]).length;
  $("capture-title").textContent = register ? "출발 전 사진 등록" : "반납 사진";
  $("photo-count").textContent = `${taken} / ${SIDES.length}면`;
  const tabs = $("side-tabs");
  tabs.replaceChildren();
  for (const s of SIDES) {
    const t = tabState(state.sides[s.id]);
    const button = document.createElement("button");
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(s.id === state.side));
    button.innerHTML = `<span>${s.ko}</span><span class="dot ${t.cls}">${t.text}</span>`;
    button.onclick = () => { state.side = s.id; renderCapture(); };
    tabs.append(button);
  }
  const meta = SIDES.find((s) => s.id === state.side);
  const side = state.sides[state.side];
  $("side-hint").textContent = register ? meta.hint : `${meta.hint} 카메라에 출발 전 사진이 겹쳐 보여요.`;
  $("ref-slot").hidden = register;
  if (!register) setThumb($("thumb-ref"), side.before, state.side, `${meta.ko} 출발 전 사진`);
  $("main-label").textContent = register ? `${meta.ko} · 출발 전` : `${meta.ko} · 반납`;
  setThumb($("thumb-main"), side[slot], state.side, `${meta.ko} ${register ? "출발 전" : "반납"} 사진`);
  $("redact-main").hidden = !side[slot] || side.status === "busy";

  const status = $("side-status");
  if (register) {
    status.textContent = side.check?.message || (side.before ? "찍었어요. 다른 면도 찍어 주세요." : "가이드에 맞춰 찍어 주세요.");
    status.dataset.state = side.check?.state || (side.before ? "done" : "");
  } else if (!side.before) {
    status.textContent = "이 면은 출발 전 사진이 없어 비교할 수 없어요.";
    status.dataset.state = "held";
  } else {
    const warnings = side.analysis ? analysisWarnings(state.side, side) : [];
    status.textContent = [side.message || "출발 전 사진과 같은 구도로 찍어 주세요.", ...warnings].join(" ");
    status.dataset.state = warnings.length && side.status === "done" ? "warn" : side.status;
  }
  const done = $("capture-done");
  if (register) {
    done.textContent = taken === SIDES.length ? "등록 완료" : `등록 완료 (${SIDES.length - taken}면 남음)`;
    done.disabled = taken !== SIDES.length;
  } else {
    done.textContent = "전체 결과 보기";
    done.disabled = !SIDES.some((s) => state.sides[s.id].analysis);
  }
  $("retry").hidden = !(!register && side.status === "error" && side.before && side.after);
}
$("capture-done").onclick = async () => {
  if (state.flow !== "register") { show("summary"); return; }
  const sides = {};
  for (const s of SIDES) {
    const photo = state.sides[s.id].before;
    sides[s.id] = {blob: photo.blob, name: photo.name, sha256: photo.sha256};
  }
  const registration = {version: 1, created_at: new Date().toISOString(), sides};
  try {
    await saveRegistration(registration);
  } catch {
    toast("휴대폰에 저장하지 못했어요. 저장 공간을 확인해 주세요.");
    return;
  }
  state.registration = registration;
  resetSides();
  state.history = [];
  show("home", {push: false});
  toast("출발 전 사진을 등록했어요. 반납할 때 ‘반납 사진 찍기’를 눌러 주세요.");
};
$("retry").onclick = () => analyze(state.side);
$("file-main").onchange = () => {
  const input = $("file-main");
  const file = input.files[0];
  input.value = "";
  if (file) setPhoto(state.side, phaseSlot(), file, file.name);
};

// ---------- 카메라 ----------
let stream = null;
let cameraSlot = null;
$("camera-main").onclick = () => openCamera(phaseSlot());
function fallbackToFile() {
  const input = $("file-main");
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
  $("camera-flip").setAttribute("aria-pressed", "true");
  const before = state.flow === "return" ? state.sides[state.side].before : null;
  $("ghost-photo").hidden = !before;
  if (before) $("ghost-photo").src = before.url;
  const meta = SIDES.find((s) => s.id === state.side);
  $("camera-tip").textContent = before
    ? `${meta.ko} · 반납 — 겹쳐 보이는 출발 전 사진에 차를 맞춰 찍어 주세요.`
    : `${meta.ko} · 출발 전 — ${meta.hint}`;
  $("camera").hidden = false;
}
function closeCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $("video").srcObject = null;
  $("camera").hidden = true;
}
$("camera-cancel").onclick = closeCamera;
$("camera-flip").onclick = () => {
  const guide = $("camera-guide");
  guide.hidden = !guide.hidden;
  if (state.flow === "return" && state.sides[state.side].before) $("ghost-photo").hidden = guide.hidden;
  $("camera-flip").setAttribute("aria-pressed", String(!guide.hidden));
};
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

// ---------- 가리기 ----------
// 번호판·얼굴을 모자이크한 사진으로 바꾼다. 원본은 버리고, 바뀐 사진으로 다시 분석한다.
const redact = {slot: null, sideId: null, bitmap: null, boxes: [], drag: null};
const redactCanvas = $("redact-canvas");
const redactCtx = redactCanvas.getContext("2d", {alpha: false});
const mosaicTile = document.createElement("canvas");
function mosaic(ctx, {x, y, w, h}) {
  const block = Math.max(12, Math.ceil(Math.max(w, h) / 4));
  mosaicTile.width = Math.max(1, Math.ceil(w / block));
  mosaicTile.height = Math.max(1, Math.ceil(h / block));
  const t = mosaicTile.getContext("2d");
  t.imageSmoothingQuality = "high";
  t.drawImage(ctx.canvas, x, y, w, h, 0, 0, mosaicTile.width, mosaicTile.height);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(mosaicTile, x, y, w, h);
  ctx.imageSmoothingEnabled = true;
}
function renderRedact() {
  redactCtx.drawImage(redact.bitmap, 0, 0);
  redact.boxes.forEach((box) => mosaic(redactCtx, box));
  const empty = !redact.boxes.length || !!redact.drag;
  $("redact-undo").disabled = $("redact-save").disabled = $("redact-apply").disabled = empty;
}
function openRedact(slot) {
  const photo = state.sides[state.side][slot];
  if (!photo) return;
  Object.assign(redact, {slot, sideId: state.side, bitmap: photo.bitmap, boxes: [], drag: null});
  redactCanvas.width = photo.width;
  redactCanvas.height = photo.height;
  renderRedact();
  $("redact").hidden = false;
}
function closeRedact() {
  $("redact").hidden = true;
  redact.bitmap = null;
}
function redactPoint(event) {
  const rect = redactCanvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(redactCanvas.width, (event.clientX - rect.left) * redactCanvas.width / rect.width)),
    y: Math.max(0, Math.min(redactCanvas.height, (event.clientY - rect.top) * redactCanvas.height / rect.height)),
  };
}
function redactBox(event) {
  const end = redactPoint(event), start = redact.drag;
  const x = Math.floor(Math.min(start.x, end.x)), y = Math.floor(Math.min(start.y, end.y));
  return {x, y, w: Math.ceil(Math.max(start.x, end.x)) - x, h: Math.ceil(Math.max(start.y, end.y)) - y};
}
redactCanvas.onpointerdown = (event) => {
  if (redact.drag || event.button !== 0) return;
  redactCanvas.setPointerCapture(event.pointerId);
  redact.drag = {...redactPoint(event), id: event.pointerId};
};
redactCanvas.onpointermove = (event) => {
  if (event.pointerId !== redact.drag?.id) return;
  const {x, y, w, h} = redactBox(event);
  renderRedact();
  redactCtx.strokeStyle = "#ffbc47";
  redactCtx.lineWidth = 3 * redactCanvas.width / redactCanvas.getBoundingClientRect().width;
  redactCtx.strokeRect(x, y, w, h);
};
redactCanvas.onpointerup = (event) => {
  if (event.pointerId !== redact.drag?.id) return;
  const box = redactBox(event);
  redact.drag = null;
  if (box.w > 2 && box.h > 2) redact.boxes.push(box);
  renderRedact();
};
redactCanvas.onpointercancel = (event) => {
  if (event.pointerId !== redact.drag?.id) return;
  redact.drag = null;
  renderRedact();
};
$("redact-main").onclick = () => openRedact(phaseSlot());
$("redact-cancel").onclick = closeRedact;
$("redact-undo").onclick = () => { redact.boxes.pop(); renderRedact(); };
function redactedBlob() {
  return new Promise((resolve) => redactCanvas.toBlob(resolve, "image/jpeg", 0.92));
}
$("redact-save").onclick = async () => {
  const blob = await redactedBlob();
  if (!blob) { toast("저장하지 못했어요."); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${redact.sideId}-${redact.slot}-redacted.jpg`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
};
$("redact-apply").onclick = async () => {
  const blob = await redactedBlob();
  if (!blob) { toast("가린 사진을 만들지 못했어요."); return; }
  const {sideId, slot} = redact;
  closeRedact();
  await setPhoto(sideId, slot, blob, `${sideId}-${slot}-redacted.jpg`);
  toast("가린 사진으로 바꿨어요.");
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
  // 출발 전에도 있던 후보는 숨기되, 펼쳤거나 이미 확인한 것은 보인다
  (side.analysis?.existing_candidates || []).forEach((c, i) => {
    if (side.showExisting || side.reviews[c.id]) list.push({id: c.id, number: `E${i + 1}`, kind: "candidate", existing: true, candidate: c});
  });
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
    ? `차량 윤곽 일치도 ${analysis.alignment.silhouette_iou.toFixed(2)} · 손상 후보 ${analysis.candidates.length}개`
    : side.status === "held"
      ? `비교를 보류했어요. ${side.message} 반납 사진의 후보는 참고로만 보여드려요.`
      : side.message;
  if (analysis?.dropped_outside_vehicle) banner.textContent += ` 차량 밖에서 나온 후보 ${analysis.dropped_outside_vehicle}개는 제외했어요.`;
  const existing = side.status === "done" ? analysis.existing_candidates?.length || 0 : 0;
  if (existing) {
    const line = document.createElement("span");
    line.className = "existing-line";
    line.textContent = `출발 전 사진의 같은 위치에도 있던 후보 ${existing}개는 제외했어요. `;
    const toggle = document.createElement("button");
    toggle.className = "link";
    toggle.textContent = side.showExisting ? "숨기기" : "보기";
    toggle.onclick = () => { side.showExisting = !side.showExisting; renderResult(); };
    line.append(toggle);
    banner.append(line);
  }
  for (const warning of analysisWarnings(state.side, side)) {
    const line = document.createElement("span");
    line.className = "warn-line";
    line.textContent = `⚠ ${warning} ${meta.ko}이 맞는지 확인해 주세요.`;
    banner.append(line);
  }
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
    const detail = t.existing ? "출발 전 같은 위치에도 후보 있음" : t.kind === "candidate" ? `점수 ${t.candidate.score.toFixed(2)} · 확률 아님` : "내가 누른 곳";
    li.innerHTML = `<span class="badge ${t.kind === "user" ? "user" : t.existing ? "existing" : ""}">${t.kind === "user" ? "U" + t.number : t.number}</span>
      <div><b></b><small>${detail}</small></div>`;
    li.querySelector("b").textContent = title;
    if (review) {
      const tag = document.createElement("span");
      tag.className = `tag ${review.decision === "hard_to_compare" ? "warn" : ""}`;
      tag.textContent = review.decision === "hard_to_compare" ? `보류 · ${REASONS[review.reason] || ""}` : DECISIONS[review.decision];
      li.querySelector("div").append(tag);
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
      const color = t.existing ? "#7b8794" : "#ff7a1a";
      ctx.lineWidth = 3 * ratio;
      ctx.strokeStyle = color;
      ctx.fillStyle = t.existing ? "rgba(123,135,148,.22)" : "rgba(255,122,26,.22)";
      ctx.fill();
      ctx.stroke();
      const [x0, y0] = t.candidate.after.bbox;
      label(ctx, String(t.number), x0 * W, y0 * H, color);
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
$("result-recapture").onclick = () => show("capture");   // 이 면의 반납 사진을 다시 찍는다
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
function renderCompare(loadReview = false) {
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
    const color = target.existing ? "#7b8794" : target.kind === "candidate" ? "#ff7a1a" : "#2f6fed";
    strokePolygon(afterView, poly, color, false);
    strokePolygon(beforeView, poly.map((p) => applyMatrix(m, p)), color, true);
  }
  const name = target.kind === "candidate" ? `후보 ${target.number} · ${target.candidate.label_ko || LABELS[target.candidate.label] || ""}` : `직접 지정 U${target.number}`;
  $("compare-title").textContent = `${meta.ko} · ${name}`;
  const outside = !beforeView.fullyInside || (target.kind === "candidate" && target.candidate.before && target.candidate.before.inside === false);
  $("compare-note").textContent = outside
    ? "대여 전 사진에서 이 위치의 일부가 사진 밖이에요(빗금). 보이지 않는 부분은 ‘없었다’는 근거가 되지 않아요."
    : (state.outline ? "점선은 대여 전 사진에서 추정한 위치예요. " : "") +
      "주변 모양을 대조하고, 반사나 가림이 있으면 ‘비교하기 어려워요’를 고르세요.";
  $("toggle-outline").setAttribute("aria-pressed", String(state.outline));
  $("toggle-outline").textContent = target.kind === "candidate" ? "후보 윤곽" : "위치 표시";
  $("zoom-level").value = (3 / state.zoom).toFixed(1) + "×";
  $("zoom-in").disabled = state.zoom <= 1.4;
  $("zoom-out").disabled = state.zoom >= 10;
  if (!loadReview) return;
  const review = side.reviews[target.id];
  for (const radio of document.querySelectorAll('input[name="decision"]')) radio.checked = review?.decision === radio.value;
  $("reason").value = review?.reason || (outside ? "out_of_frame" : "reflection");
  $("memo").value = review?.note || "";
  $("reason-field").hidden = review?.decision !== "hard_to_compare";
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
  show(state.history.pop() || "result", {push: false});
  toast("확인 결과를 저장했어요.");
};
window.addEventListener("resize", () => {
  if (!$("result").hidden) drawResultCanvas(state.sides[state.side]);
  if (!$("compare").hidden) renderCompare();
});

// ---------- 요약과 저장 ----------
function renderSummary() {
  confirmFinish = false;
  $("finish").textContent = "점검 끝내기";
  const box = $("summary-cards");
  box.replaceChildren();
  let reviewCount = 0;
  let targetCount = 0;
  for (const s of SIDES) {
    const side = state.sides[s.id];
    const card = document.createElement("button");
    card.className = "card summary-card";
    const targets = targetsOf(side);
    const reviewed = targets.filter((t) => side.reviews[t.id]).length;
    if (side.status === "done") {
      reviewCount += reviewed;
      targetCount += targets.length;
    }
    const items = [];
    if (side.status === "empty") items.push(side.before ? "반납 사진을 아직 찍지 않았어요" : "출발 전 사진이 없어요");
    if (side.status === "done") {
      const details = [`손상 후보 ${side.analysis.candidates.length}개`];
      if (side.analysis.existing_candidates?.length) details.push(`기존 ${side.analysis.existing_candidates.length}개 제외`);
      if (side.userTargets.length) details.push(`직접 지정 ${side.userTargets.length}곳`);
      if (targets.length) details.push(`확인 ${reviewed}/${targets.length}`);
      items.push(details.join(" · "));
    }
    if (side.status === "held" || side.status === "error") items.push(side.message || "비교를 보류했어요");
    items.push(...analysisWarnings(s.id, side).map((w) => `⚠ ${w}`));
    for (const t of targets) {
      const r = side.reviews[t.id];
      if (!r) continue;
      const name = t.kind === "candidate" ? `후보 ${t.number}` : `U${t.number}`;
      items.push(`${name}: ${DECISIONS[r.decision]}${r.reason ? ` (${REASONS[r.reason]})` : ""}`);
      if (r.note) items.push(r.note);
    }
    card.innerHTML = `<span class="mini"></span><span class="summary-copy"><b>${s.ko}</b>
      <span class="dot ${STATUS_CLASS[side.status] || ""}">${STATUS_TEXT[side.status]}</span></span>`;
    const preview = side.after || side.before;
    const mini = card.querySelector(".mini");
    if (preview) {
      const image = new Image();
      image.src = preview.url;
      image.alt = "";
      mini.append(image);
    } else {
      mini.innerHTML = guideSVG(s.id);
    }
    for (const text of items) {
      const line = document.createElement("small");
      line.textContent = text;
      card.querySelector(".summary-copy").append(line);
    }
    card.onclick = () => { state.side = s.id; show(side.analysis && side.status !== "error" ? "result" : "capture"); };
    box.append(card);
  }
  $("review-count").textContent = targetCount ? `비교 가능한 위치 ${targetCount}곳 중 ${reviewCount}곳 확인`
    : "차량 방향을 선택해 사진과 분석 상태를 확인하세요.";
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
  return {record_version: "1", created_at: new Date().toISOString(), mode: "live", sides};
}
$("download-json").onclick = (event) => {
  event.preventDefault();
  const blob = new Blob([JSON.stringify(buildRecord(), null, 2)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `was-it-there-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "")}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
let confirmFinish = false;
$("finish").onclick = async () => {
  if (!confirmFinish) {
    confirmFinish = true;
    $("finish").textContent = "한 번 더 누르면 출발 전 사진을 지워요";
    return;
  }
  await deleteRegistration().catch(() => {});
  state.registration = null;
  resetSides();
  state.history = [];
  show("home", {push: false});
  toast("점검을 끝내고 출발 전 사진을 지웠어요.");
};
$("download").onclick = async () => {
  const button = $("download");
  button.disabled = true;
  button.textContent = "리포트 만드는 중…";
  try {
    const sides = {};
    for (const s of SIDES) {
      const side = state.sides[s.id];
      sides[s.id] = {meta: s, before: side.before, after: side.after, analysis: side.analysis,
        reviews: side.reviews, targets: side.status === "done" || side.status === "held" ? targetsOf(side) : []};
    }
    const blob = await buildReportPNG({record: buildRecord(), sides, labels: {decisions: DECISIONS, reasons: REASONS, damage: LABELS}});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `was-it-there-report-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "")}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    toast("점검 리포트를 저장했어요.");
  } catch {
    toast("리포트를 만들지 못했어요. 원본 기록(JSON)은 아래 링크로 저장할 수 있어요.");
  } finally {
    button.disabled = false;
    button.textContent = "점검 리포트 저장";
  }
};

loadRegistration().then((reg) => {
  state.registration = reg || null;
  renderHome();
});
show("home", {push: false});
