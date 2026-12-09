import { HandLandmarker, FilesetResolver } from "/static/vendor/vision_bundle.mjs";
import { AirWriter } from "/static/airwrite.js?v=3.3";

const $ = (s) => document.querySelector(s);
const GOOGLE_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const S = { gestures: [], counts: {}, tokens: [], rec: null, landmarker: null, running: false,
  lastTime: -1, stable: { label: null, n: 0 }, cooldown: 0, busy: false, lastPred: 0,
  lastFrame: performance.now(), fps: 0,
  trail: [], trailT: 0,              // index-fingertip path for moving gestures (one point / 40 ms)
  langs: {}, words: {} };           // languages and word translations from the server
const TRAIL_LEN = 16, TRAIL_MS = 40;
S.air = new AirWriter();           // air writing: letters drawn with the index finger
const video = $("#video"), canvas = $("#overlay");

/* ---------- helpers ---------- */
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const k of kids.flat()) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
function setStatus(msg, err = false) {
  const s = $("#status"); s.textContent = msg; s.title = msg; s.classList.toggle("err", err);
}
async function api(path, opts = {}) {
  const r = await fetch("/api" + path, {
    headers: { "Content-Type": "application/json" }, ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!r.ok) {
    let m = r.statusText;
    try {
      const j = await r.json();
      if (typeof j.detail === "string") m = j.detail;
      else if (Array.isArray(j.detail) && j.detail.length) {   // validation errors: show the first one only
        const d = j.detail[0];
        m = `Server rejected the data (${j.detail.length} problem${j.detail.length > 1 ? "s" : ""}): ${d.msg} at ${(d.loc || []).join(".")}`;
      }
    } catch {}
    throw new Error(m.length > 300 ? m.slice(0, 300) + "..." : m);
  }
  return r;
}
const getJSON = async (p) => (await api(p)).json();
const postJSON = async (p, body) => (await api(p, { method: "POST", body })).json();
const setBar = (v) => { $("#bar-fill").style.width = (v * 100).toFixed(0) + "%"; };

/* ---------- camera + MediaPipe ---------- */
async function initLandmarker() {
  setStatus("Loading hand model...");
  const fileset = await FilesetResolver.forVisionTasks("/static/vendor/wasm");
  let modelUrl = "/static/models/hand_landmarker.task";
  try { const r = await fetch(modelUrl, { method: "HEAD" }); if (!r.ok) throw 0; } catch { modelUrl = GOOGLE_MODEL; }
  const make = (delegate) => HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: modelUrl, delegate }, runningMode: "VIDEO", numHands: 2,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  try { S.landmarker = await make("GPU"); } catch { S.landmarker = await make("CPU"); }
}
$("#btn-camera").onclick = async () => {
  try {
    setStatus("Starting camera...");
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    await video.play();
    if (!S.landmarker) await initLandmarker();
    S.running = true; requestAnimationFrame(loop);
    $("#btn-camera").disabled = true;
    setStatus("Camera running. Show your hand.");
  } catch (e) { setStatus("Camera or model error: " + e.message, true); }
};
function loop() {
  if (!S.running) return;
  if (video.readyState >= 2 && video.currentTime !== S.lastTime) {
    S.lastTime = video.currentTime;
    const now = performance.now();
    const res = S.landmarker.detectForVideo(video, now);
    S.fps = 0.9 * S.fps + 0.1 * (1000 / Math.max(1, now - S.lastFrame)); S.lastFrame = now;
    onResult(res, now);
  }
  requestAnimationFrame(loop);
}
const HAND_COLOR = { Right: "#13A89E", Left: "#F2A541" };
function drawHand(ctx, lm, side) {
  const w = canvas.width, hgt = canvas.height;
  ctx.lineWidth = 3; ctx.strokeStyle = HAND_COLOR[side];
  for (const c of HandLandmarker.HAND_CONNECTIONS) {
    ctx.beginPath(); ctx.moveTo(lm[c.start].x * w, lm[c.start].y * hgt);
    ctx.lineTo(lm[c.end].x * w, lm[c.end].y * hgt); ctx.stroke();
  }
  ctx.fillStyle = "#fff";
  for (const p of lm) { ctx.beginPath(); ctx.arc(p.x * w, p.y * hgt, 4, 0, 7); ctx.fill(); }
}
/* ---------- air writing: draw letters with the index finger (see airwrite.js) ---------- */
function airFrame(found, ctx, now) {
  const aspect = video.videoHeight / video.videoWidth || 0.75;
  const lm = found.length ? found[0] : null;
  if (lm) drawHand(ctx, lm, "Right");
  const events = S.air.update(lm, now, aspect);
  ctx.lineWidth = 6; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = "#F2A541";
  for (const s of S.air.strokes) {           // ink: stored mirrored, so convert back to camera coordinates
    ctx.beginPath();
    s.forEach(([x, y], i) => { const px = (1 - x) * canvas.width, py = (y / aspect) * canvas.height; if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
    ctx.stroke();
  }
  if (lm && S.air.pen) { ctx.fillStyle = "#F2A541"; ctx.beginPath(); ctx.arc(lm[8].x * canvas.width, lm[8].y * canvas.height, 9, 0, 7); ctx.fill(); }
  $("#hand").textContent = !lm ? "No hand" : S.air.pen ? "pen down" : "pen up (point with the index finger)";
  $("#motion").textContent = S.air.strokes.length ? "writing" : "air";
  $("#fingers").textContent = "-";
  setBar(S.air.strokes.length && S.air.idleSince !== null ? Math.min(1, (now - S.air.idleSince) / 1000) : 0);   // fills while the letter is being finished
  for (const e of events) {
    if (e.type === "letter") {
      $("#pred").textContent = `air: ${e.ch} (${(e.confidence * 100).toFixed(0)}%)`;
      applyAction({ kind: "letter", value: e.ch, label: "air_" + e.ch },
        { conf: e.confidence, alts: e.top.map((t) => ({ label: t.label, confidence: t.confidence })) });
    } else applyAction({ kind: "command", value: "space", label: "air_space" });
  }
}
$("#chk-air").onchange = () => {
  S.air.reset();
  if ($("#chk-air").checked) {
    $("#chk-recognize").checked = false;
    setStatus(S.running ? "Air writing: point with only your index finger and draw a capital letter in the air." : "Air writing is on. Start the camera, then point and draw letters.");
  } else setBar(0);
};
function drawTrail(ctx) {
  if (S.trail.length < 2) return;
  ctx.lineWidth = 4; ctx.strokeStyle = "rgba(242,165,65,.8)"; ctx.beginPath();
  S.trail.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x * canvas.width, y * canvas.height));
  ctx.stroke();
}
function onResult(res, now) {
  if (canvas.width !== video.videoWidth) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; }
  const ctx = canvas.getContext("2d"); ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("#fps").textContent = S.fps.toFixed(0) + " FPS";
  const found = res.landmarks || [];
  if ($("#chk-air").checked) { airFrame(found, ctx, now); return; }
  if (!found.length) { $("#hand").textContent = "No hand"; $("#fingers").textContent = "-"; S.stable = { label: null, n: 0 }; S.lastFired = null; S.trail = []; setBar(0); return; }
  // moving gestures follow the index fingertip (landmark 8) of a single hand
  if (found.length === 1) {
    if (now - S.trailT >= TRAIL_MS) {
      S.trailT = now; S.trail.push([found[0][8].x, found[0][8].y]);
      if (S.trail.length > TRAIL_LEN) S.trail.shift();
    }
    drawTrail(ctx);
  } else S.trail = [];
  // MediaPipe labels handedness as if the image were mirrored (selfie view). The camera frame
  // we give it is not mirrored, so swap the label to get the person's real left / right hand.
  // y is scaled by height/width so x, y and z use the same unit (angles stay correct).
  const aspect = video.videoHeight / video.videoWidth || 0.75;
  const hands = found.map((lm, i) => {
    const raw = res.handedness?.[i]?.[0]?.categoryName || "Right";
    const side = raw === "Left" ? "Right" : "Left";
    drawHand(ctx, lm, side);
    return { side, landmarks: lm.map((p) => [p.x, p.y * aspect, p.z]) };
  });
  // if both hands get the same label (rare), use their position on screen instead
  if (hands.length === 2 && hands[0].side === hands[1].side) {
    const [a, b] = hands[0].landmarks[0][0] < hands[1].landmarks[0][0] ? [0, 1] : [1, 0];
    hands[a].side = "Right"; hands[b].side = "Left";   // on-camera left = person's right
  }
  $("#hand").textContent = hands.length === 2 ? "2 hands (left + right)" : `1 hand (${hands[0].side.toLowerCase()})`;
  if (S.rec && S.rec.phase === "capture") capture(hands, now);
  else if ($("#chk-recognize").checked) recognize(hands, now);
}

/* ---------- data collection ---------- */
function startRecording(label) {
  if (!S.running) return setStatus("Start the camera first.", true);
  if (S.rec) return;
  S.rec = { label, phase: "wait", buf: [], target: 100, last: 0 };
  let n = 3;
  const t = setInterval(() => {
    setStatus(`Get ready to show "${label}"... ${n}`);
    if (n-- <= 0) { clearInterval(t); S.rec.phase = "capture"; $("#rec-progress").hidden = false; }
  }, 700);
}
function capture(hands, now) {
  const r = S.rec;
  if (now - r.last < 60) return;
  r.last = now; r.buf.push(hands);
  $("#rec-progress").max = r.target; $("#rec-progress").value = r.buf.length;
  setStatus(`Recording "${r.label}": ${r.buf.length}/${r.target}`);
  if (r.buf.length >= r.target) finishRecording();
}
async function finishRecording() {
  const r = S.rec; S.rec = null; $("#rec-progress").hidden = true;
  try {
    const j = await postJSON("/samples", { label: r.label, samples: r.buf });
    S.counts[r.label] = j.count; setStatus(`Saved ${r.buf.length} samples for "${r.label}" (total ${j.count}).`);
  } catch (e) { setStatus(e.message, true); }
  renderGestures();
}
async function clearSamples(label) {
  await api("/samples/" + encodeURIComponent(label), { method: "DELETE" });
  S.counts[label] = 0; renderGestures();
}
async function saveGestures() { await api("/gestures", { method: "PUT", body: S.gestures }); }
async function removeGesture(label) {
  S.gestures = S.gestures.filter((g) => g.label !== label);
  await saveGestures(); await clearSamples(label); renderPalette();
}
function renderGestures() {
  const tb = $("#gesture-rows"); tb.replaceChildren();
  for (const g of S.gestures) {
    tb.append(h("tr", {},
      h("td", {}, g.label, g.builtin ? h("span", { class: "badge", title: "Works without training" }, "built-in") : "",
        h("div", { class: "how" }, g.how || "Your own gesture (record + train)")),
      h("td", {}, g.kind), h("td", {}, g.value),
      h("td", { class: "num" }, S.counts[g.label] || 0,
        S.public?.[g.label] ? h("div", { class: "how", title: "Samples in the public dataset" }, `+${S.public[g.label]} public`) : ""),
      h("td", { class: "actions" },
        h("button", { class: "sm", onclick: () => startRecording(g.label) }, "Record"),
        h("button", { class: "sm ghost", onclick: () => clearSamples(g.label) }, "Clear"),
        h("button", { class: "sm ghost", onclick: () => removeGesture(g.label) }, "\u2715"))));
  }
}
$("#g-kind").onchange = () => {
  const kind = $("#g-kind").value, cmd = kind === "command";
  $("#g-value").hidden = cmd; $("#g-command").hidden = !cmd;
  $("#g-value").placeholder = kind === "letter" ? "letter (e.g. A)" : "text to write (e.g. Water)";
  $("#g-value").maxLength = kind === "letter" ? 3 : 60;
};
$("#add-form").onsubmit = async (e) => {
  e.preventDefault();
  const label = $("#g-label").value.trim(), kind = $("#g-kind").value;
  const value = kind === "command" ? $("#g-command").value : $("#g-value").value.trim();
  if (!value) return setStatus("Enter the text this gesture writes.", true);
  if (S.gestures.some((g) => g.label === label)) return setStatus("Label already exists.", true);
  S.gestures.push({ label, kind, value });
  try { await saveGestures(); } catch (err) { S.gestures.pop(); return setStatus(err.message, true); }
  $("#add-form").reset(); $("#g-kind").onchange(); renderGestures(); renderPalette();
};
$("#btn-reset-g").onclick = async () => {
  if (!confirm("Replace the gesture list with the default built-in gestures? Recorded samples are kept.")) return;
  try { S.gestures = await postJSON("/gestures/reset", {}); renderGestures(); renderPalette(); setStatus("Default gestures restored."); }
  catch (e) { setStatus(e.message, true); }
};

/* ---------- training ---------- */
function renderMetrics(m) {
  const box = $("#metrics"); box.replaceChildren();
  if (!m || !m.labels) return;
  const kpi = (v, l) => h("div", { class: "kpi" }, h("b", {}, v), h("span", {}, l));
  const pct = (x) => (x * 100).toFixed(1) + "%";
  if (m.title) box.append(h("h3", {}, m.title));
  if (m.note) box.append(h("p", { class: "hint" }, m.note));
  box.append(h("div", { class: "metrics-grid" },
    kpi(m.best_model, m.comparison && m.comparison.length ? "best model" : "method"), kpi(pct(m.accuracy), "test accuracy"),
    kpi(pct(m.macro_precision), "macro precision"), kpi(pct(m.macro_recall), "macro recall"),
    kpi(pct(m.macro_f1), "macro F1"), kpi(`${m.n_train} / ${m.n_test}`, "train / test samples")));
  if (m.comparison && m.comparison.length) box.append(h("h3", {}, "Model comparison"),
    h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Model"), h("th", {}, "Test accuracy"))),
      h("tbody", {}, m.comparison.map((c) => h("tr", {}, h("td", {}, c.model), h("td", {}, pct(c.accuracy)))))));
  if (m.public_samples && Object.values(m.public_samples).some((n) => n > 0)) box.append(h("h3", {}, "Training data per gesture"),
    h("table", {}, h("thead", {}, h("tr", {}, ["Gesture", "Your samples", "Public dataset", "Total"].map((t) => h("th", {}, t)))),
      h("tbody", {}, m.labels.map((l) => h("tr", {}, h("td", {}, l), h("td", {}, m.own_samples[l] || 0),
        h("td", {}, m.public_samples[l] || 0), h("td", {}, m.samples_per_class[l]))))));
  box.append(h("h3", {}, "Per-gesture results"),
    h("table", {}, h("thead", {}, h("tr", {}, ["Gesture", "Precision", "Recall", "F1", "Test samples"].map((t) => h("th", {}, t)))),
      h("tbody", {}, m.labels.map((l) => { const c = m.per_class[l];
        return h("tr", {}, h("td", {}, l), h("td", {}, pct(c.precision)), h("td", {}, pct(c.recall)), h("td", {}, pct(c["f1-score"])), h("td", {}, c.support)); }))));
  const max = Math.max(1, ...m.confusion_matrix.flat());
  const cols = m.cm_labels || m.labels;   // built-in test adds an "other" column (any other gesture)
  box.append(h("h3", {}, "Confusion matrix (rows = actual, columns = predicted)"),
    h("table", { class: "cm" }, h("thead", {}, h("tr", {}, h("th", {}, ""), cols.map((l) => h("th", {}, l)))),
      h("tbody", {}, m.confusion_matrix.map((row, i) => h("tr", {}, h("th", {}, m.labels[i]),
        row.map((v) => h("td", { style: `background:rgba(19,168,158,${(v / max).toFixed(2)})` }, v)))))));
}
$("#btn-train").onclick = async () => {
  const b = $("#btn-train"); b.disabled = true; setStatus("Training models...");
  try {
    const m = await postJSON("/train", { include_public: $("#chk-public").checked }); renderMetrics(m);
    setStatus(`Trained. Best: ${m.best_model}, accuracy ${(m.accuracy * 100).toFixed(1)}%. Use mode "My trained model" in Compose.`);
  } catch (e) { setStatus(e.message, true); }
  b.disabled = false;
};
$("#btn-eval").onclick = async () => {
  const b = $("#btn-eval"); b.disabled = true; setStatus("Testing built-in gestures on the public dataset...");
  try { const m = await postJSON("/evaluate/builtin", {}); renderMetrics(m); setStatus(`Built-in gestures: ${(m.accuracy * 100).toFixed(1)}% on ${m.n_test} real hand samples.`); }
  catch (e) { setStatus(e.message, true); }
  b.disabled = false;
};
$("#btn-eval-motion").onclick = async () => {
  const b = $("#btn-eval-motion"); b.disabled = true; setStatus("Testing moving gestures on the public dataset...");
  try { const m = await postJSON("/evaluate/motion", {}); renderMetrics(m); setStatus(`Moving gestures: ${(m.accuracy * 100).toFixed(1)}% on ${m.n_test} real fingertip paths.`); }
  catch (e) { setStatus(e.message, true); }
  b.disabled = false;
};
function renderDatasetInfo(d) {
  S.public = d.available ? d.counts : {};
  $("#dataset-info").textContent = (d.available
    ? `Public datasets (${d.source}, ${d.license}): ${d.samples} real hand samples, gestures ${Object.entries(d.mapping).map(([k, v]) => k + " = " + v).join(", ")}; "fist" is the rest position and writes nothing; training uses up to 1000 per gesture.`
    : "Public hand dataset not found: run tools/download_datasets.py once to add it.")
    + (d.motion?.available ? ` Plus ${d.motion.samples} real fingertip paths for the moving gestures (circles).` : "");
  $("#chk-public").disabled = !d.available; if (!d.available) $("#chk-public").checked = false;
}

/* ---------- recognition + document ---------- */
const FINGER_ABBR = ["T", "I", "M", "R", "P"];
async function recognize(hands, now) {
  if (S.busy || now - S.lastPred < 100) return;
  S.busy = true; S.lastPred = now;
  try {
    const body = { hands, mode: $("#mode").value };
    if (hands.length === 1 && S.trail.length === TRAIL_LEN) {
      body.trail = S.trail.slice(); body.aspect = video.videoHeight / video.videoWidth || 0.75;
    }
    const r = await postJSON("/predict", body);
    const thr = Number($("#thr").value) / 100;
    const moving = r.label.startsWith("circle");
    // a held gesture needs the hand to be still; a circle only needs a few matching readings
    const need = moving ? Math.min(3, Number($("#hold").value)) : Number($("#hold").value);
    const handMoving = !moving && r.motion && r.motion.label !== "stop" && r.motion.confidence >= 0.5;
    $("#pred").textContent = `${r.label} (${(r.confidence * 100).toFixed(0)}%)`;
    $("#motion").textContent = moving ? (r.label.endsWith("counterclockwise") ? "↺ circle" : "↻ circle")
      : handMoving ? "moving" : "still";
    // which fingers the built-in recogniser thinks are up: T I M R P (thumb..pinky)
    $("#fingers").textContent = r.fingers ? r.fingers.map((f) => f.side[0] + ": " +
      f.scores.map((s, i) => (s >= 0.5 ? FINGER_ABBR[i] : "_")).join("")).join("  ") : "-";
    if (r.confidence >= thr && !handMoving) S.stable = S.stable.label === r.label
      ? { label: r.label, n: S.stable.n + 1, sum: S.stable.sum + r.confidence } : { label: r.label, n: 1, sum: r.confidence };
    else S.stable = { label: null, n: 0 };
    // a gesture fires once; it can fire again after the hands drop or a different gesture is held
    if (S.lastFired && S.stable.label && S.stable.label !== S.lastFired && S.stable.n >= 3) S.lastFired = null;
    const again = S.stable.label !== null && S.stable.label === S.lastFired;
    setBar(again ? 0 : Math.min(1, S.stable.n / need));
    if (!again && S.stable.n >= need && performance.now() > S.cooldown) {
      // average confidence over the hold, plus the runner-up gestures, kept so the word can be reviewed
      const meta = { conf: S.stable.sum / S.stable.n, alts: r.top };
      S.cooldown = performance.now() + 1000; S.lastFired = r.label; S.stable = { label: null, n: 0 }; setBar(0);
      if (moving) S.trail = [];          // start a fresh path for the next circle
      applyAction(r.action, meta);
    }
  } catch (e) { setStatus(e.message, true); $("#chk-recognize").checked = false; }
  finally { S.busy = false; }
}
const lang = () => $("#lang").value || "en";
const translateWord = (w) => (lang() === "en" ? w : S.words[w.trim().toLowerCase()]?.[lang()] || w);
const sec = () => (S.tpl ? { sec: S.tpl.idx } : {});   // which template section a token belongs to
function applyAction(g, meta = {}) {
  if (!g) return;
  if (S.editing) return setStatus("Finish editing first (press Done or Cancel).", true);
  if (g.kind === "word") {
    S.tokens.push({ kind: "word", text: g.value, label: g.label, ...sec(), ...meta });
    if ($("#chk-speak").checked) speak(translateWord(g.value));
  } else if (g.kind === "letter") {
    S.tokens.push({ kind: "letter", text: g.value, label: g.label, ...sec(), ...meta });
    if ($("#chk-speak").checked) speak(g.value);
  } else if (g.value === "undo") S.tokens.pop();
  else if (g.value === "clear") { S.tokens = []; S.base = []; if (S.tpl) S.tpl.idx = 0; }
  else if (g.value === "generate") downloadPdf();
  else if (g.value === "speak") speakDocument();
  else if (S.tpl && g.value === "heading") nextSection();     // with a template, "heading" moves to the next section
  else S.tokens.push({ kind: "command", name: g.value, label: g.label, ...sec(), ...meta });
  refresh();
}

/* ---------- review: flag uncertain gestures, fix with one tap ---------- */
const UNSURE = 0.9;            // a gesture recognised below this confidence is flagged for review
const REVIEWABLE = new Set(["heading", "bullet", "newline", "space"]);   // commands that only edit the text
S.stats = { fixed: 0, kept: 0, removed: 0 };
const isUnsure = (t) => t.conf !== undefined && !t.checked && t.conf < UNSURE;
function tokenFromGesture(g, old) {
  return g.kind === "command" ? { kind: "command", name: g.value, label: g.label, conf: 1, checked: true }
    : { kind: g.kind, text: g.value, label: g.label, conf: 1, checked: true, alts: old.alts };
}
function closeFix() { document.querySelector(".fixmenu")?.remove(); }
function openFix(i, chip) {
  closeFix();
  const t = S.tokens[i];
  const alts = (t.alts || []).filter((a) => a.label !== t.label)
    .map((a) => ({ a, g: S.gestures.find((g) => g.label === a.label)
      || (a.label.startsWith("air_") ? { kind: "letter", value: a.label.slice(4), label: a.label } : null) }))
    .filter(({ g }) => g && (g.kind !== "command" || REVIEWABLE.has(g.value)));
  const item = (text, cls, fn) => h("button", { class: "sm " + cls, onclick: (e) => { e.stopPropagation(); closeFix(); fn(); refresh(); } }, text);
  const menu = h("div", { class: "fixmenu" },
    h("div", { class: "how" }, t.conf !== undefined ? `Recognised as "${t.label.replace("air_", "")}" (${(t.conf * 100).toFixed(0)}% sure)` : "Added by hand"),
    item("✓ Correct", "primary", () => { t.checked = true; S.stats.kept++; }),
    alts.map(({ a, g }) => item(`Change to ${g.kind === "command" ? "[" + g.value + "]" : translateWord(g.value)} (${(a.confidence * 100).toFixed(0)}%)`, "",
      () => { S.tokens[i] = tokenFromGesture(g, t); S.stats.fixed++; })),
    item("✕ Remove", "ghost", () => { S.tokens.splice(i, 1); S.stats.removed++; }));
  document.body.append(menu);
  const r = chip.getBoundingClientRect();
  menu.style.left = Math.min(r.left, innerWidth - 230) + "px"; menu.style.top = r.bottom + 4 + "px";
}
document.addEventListener("click", (e) => { if (!e.target.closest(".fixmenu")) closeFix(); });
window.GestureDoc = { S, applyAction, airFrame, refresh: () => refresh() };   // for testing in the browser console
const strip = ({ kind, text, name }) => ({ kind, text, name });
const tr = (o) => (o && (o[lang()] || o.en)) || "";        // pick the text for the chosen language
function docBody() {
  const body = { title: $("#doc-title").value.trim() || "Gesture Document", author: $("#doc-author").value.trim(),
    lang: lang(), base_blocks: S.base };
  if (S.tpl) body.sections = S.tpl.sections.map((s, i) => ({ heading: tr(s.heading),
    tokens: S.tokens.filter((t) => t.sec === i).map(strip) }));
  else body.tokens = S.tokens.map(strip);
  return body;
}
let timer;
function refresh() {
  saveDraft(); renderTplInfo();
  const list = $("#token-list"); list.replaceChildren();
  S.tokens.forEach((t, i) => {
    const chip = h("span", {
      class: "tok" + (t.kind === "command" ? " cmd" : t.kind === "letter" ? " letter" : "") + (isUnsure(t) ? " unsure" : ""),
      title: isUnsure(t) ? `Not sure (${(t.conf * 100).toFixed(0)}%). Click to confirm or change.` : "Click to correct or remove",
      onclick: (e) => { e.stopPropagation(); openFix(i, chip); },
    }, (isUnsure(t) ? "? " : "") + (t.kind === "command" ? "[" + t.name + "]" : t.kind === "word" ? translateWord(t.text) : t.text));
    list.append(chip);
  });
  const n = S.tokens.filter(isUnsure).length, s = S.stats;
  $("#review-info").textContent = (n ? `${n} gesture${n > 1 ? "s were" : " was"} recognised with low confidence (amber ?): click ${n > 1 ? "them" : "it"} to confirm or change. ` : "")
    + (s.fixed + s.kept + s.removed ? `Review so far: ${s.kept} confirmed, ${s.fixed} changed, ${s.removed} removed.` : (n ? "" : "Click any word to correct or remove it."));
  clearTimeout(timer);
  timer = setTimeout(async () => {
    try { S.doc = await postJSON("/document", docBody()); renderPreview(S.doc); } catch (e) { setStatus(e.message, true); }
  }, 150);
}
function renderPreview(d) {
  const p = $("#preview"); p.replaceChildren(h("h2", {}, d.title));
  let ul = null;
  for (const b of d.blocks) {
    if (b.type === "bullet") { if (!ul) { ul = h("ul"); p.append(ul); } ul.append(h("li", {}, b.text)); continue; }
    ul = null; p.append(h(b.type === "heading" ? "h3" : "p", {}, b.text));
  }
}
async function downloadPdf() {
  try {
    const r = await api("/pdf", { method: "POST", body: docBody() });
    const blob = await r.blob();
    const name = ((r.headers.get("Content-Disposition") || "").match(/filename="(.+?)"/) || [])[1] || "document.pdf";
    const a = h("a", { href: URL.createObjectURL(blob), download: name });
    document.body.append(a); a.click(); a.remove();
    setStatus("PDF generated: " + name);
  } catch (e) { setStatus(e.message, true); }
}
function speak(text) {
  if (!("speechSynthesis" in window)) return setStatus("This browser cannot speak.", true);
  const info = S.langs[lang()] || { speech: "en-IN", name: "English" };
  const u = new SpeechSynthesisUtterance(text); u.lang = info.speech;
  const prefix = info.speech.slice(0, 2).toLowerCase();
  const voice = speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().replace("_", "-").startsWith(prefix));
  if (voice) u.voice = voice;
  else if (lang() !== "en") setStatus(`No ${info.name} voice is installed on this computer, so the browser may read it wrongly or stay silent. (Windows: Settings > Time & language > Speech > Add voices.)`, true);
  speechSynthesis.cancel(); speechSynthesis.speak(u);
}
function speakDocument() { if (S.doc) speak(S.doc.text.replace(/\n- /g, "\n")); }
function downloadTxt() {
  if (!S.doc) return;
  const name = (($("#doc-title").value.trim() || "document").replace(/[^A-Za-z0-9_-]+/g, "_") || "document") + ".txt";
  const a = h("a", { href: URL.createObjectURL(new Blob([S.doc.text], { type: "text/plain;charset=utf-8" })), download: name });
  document.body.append(a); a.click(); a.remove();
  setStatus("Text file saved: " + name);
}
function renderPalette() {
  const p = $("#palette"); p.replaceChildren();
  for (const g of S.gestures) p.append(h("button", { class: "sm" + (g.kind === "command" ? " cmdbtn" : g.kind === "letter" ? " letterbtn" : ""), title: (g.how ? g.how + ". " : "") + "Click to add manually (backup if the camera fails)", onclick: () => applyAction(g) },
    g.kind === "command" ? "[" + g.value + "]" : g.kind === "word" ? translateWord(g.value) : g.value));
}
function renderLanguages(info) {
  S.langs = info.languages; S.words = info.words;
  $("#lang").replaceChildren(...Object.entries(info.languages).map(([code, l]) => h("option", { value: code }, l.name)));
}
$("#btn-undo").onclick = () => { S.tokens.pop(); refresh(); };
$("#btn-clear").onclick = () => {
  if ((S.tokens.length || S.base.length) && !confirm("Clear the whole document and start again?")) return;
  S.tokens = []; S.base = []; S.stats = { fixed: 0, kept: 0, removed: 0 }; if (S.tpl) S.tpl.idx = 0; refresh();
};
$("#btn-pdf").onclick = downloadPdf;
$("#btn-txt").onclick = downloadTxt;
$("#btn-speak-doc").onclick = speakDocument;
$("#lang").onchange = () => { renderPalette(); renderTemplates(); refresh(); };
$("#doc-title").oninput = refresh;
$("#thr").oninput = () => { $("#thr-v").textContent = $("#thr").value + "%"; };
$("#hold").oninput = () => { $("#hold-v").textContent = $("#hold").value; };
document.querySelectorAll(".tab").forEach((t) => t.onclick = () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".tabpane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
});

/* ---------- templates ---------- */
S.base = []; S.tpl = null; S.templates = []; S.editing = null;
function renderTemplates() {
  const sel = $("#tpl"), cur = S.tpl ? S.tpl.id : "";
  sel.replaceChildren(h("option", { value: "" }, "No template"), ...S.templates.map((t) => h("option", { value: t.id }, tr(t.name))));
  sel.value = cur;
}
function renderTplInfo() {
  const el = $("#tpl-info"), btn = $("#btn-next-sec");
  btn.hidden = !S.tpl;
  if (!S.tpl) { el.textContent = ""; return; }
  const n = S.tpl.sections.length, i = S.tpl.idx, s = S.tpl.sections[i];
  el.textContent = `Now filling "${tr(s.heading)}" (${i + 1} of ${n}): ${s.hint}. ` +
    (i < n - 1 ? "Point with both hands (or press Next section) to move on." : "This is the last section.");
  btn.disabled = i >= n - 1;
}
function nextSection() {
  if (!S.tpl) return;
  if (S.tpl.idx < S.tpl.sections.length - 1) S.tpl.idx++;
  setStatus(`Next section: ${tr(S.tpl.sections[S.tpl.idx].heading)}`);
}
$("#btn-next-sec").onclick = () => { nextSection(); refresh(); };
$("#tpl").onchange = () => {
  const t = S.templates.find((x) => x.id === $("#tpl").value);
  if ((S.tokens.length || S.base.length) && !confirm("Starting a template replaces the current document. Continue?")) {
    $("#tpl").value = S.tpl ? S.tpl.id : ""; return;
  }
  S.tokens = []; S.base = [];
  S.tpl = t ? { id: t.id, sections: t.sections, idx: 0 } : null;
  if (t) $("#doc-title").value = tr(t.name);
  refresh();
};

/* ---------- edit mode ---------- */
function startEdit() {
  if (!S.doc || S.editing) return;
  S.editing = S.doc.blocks.map((b) => ({ type: b.type, text: b.text }));
  $("#chk-recognize").checked = false;            // gestures are paused while editing
  $("#preview").hidden = true; $("#editor").hidden = false; $("#btn-edit").disabled = true;
  renderEditor();
}
function renderEditor() {
  const box = $("#editor"), E = S.editing; box.replaceChildren();
  box.append(h("p", { class: "hint" }, "Retype lines, change the style, move or delete lines. Gesture recognition is paused. Press Done to keep your changes: the text becomes fixed and new gestures are added after it."));
  const move = (i, d) => { [E[i], E[i + d]] = [E[i + d], E[i]]; renderEditor(); };
  E.forEach((b, i) => {
    const ta = h("textarea", { rows: "2", oninput: (e) => { b.text = e.target.value; } }); ta.value = b.text;
    const sel = h("select", { onchange: (e) => { b.type = e.target.value; } },
      ["heading", "paragraph", "bullet"].map((t) => h("option", { value: t }, t))); sel.value = b.type;
    const btn = (label, title, fn, off) => { const x = h("button", { class: "sm ghost", title, onclick: fn }, label); x.disabled = !!off; return x; };
    box.append(h("div", { class: "erow" }, sel, ta,
      btn("↑", "Move up", () => move(i, -1), i === 0), btn("↓", "Move down", () => move(i, 1), i === E.length - 1),
      btn("✕", "Delete line", () => { E.splice(i, 1); renderEditor(); })));
  });
  const add = (type) => h("button", { class: "sm", onclick: () => { E.push({ type, text: "" }); renderEditor(); } }, "+ " + type);
  box.append(h("div", { class: "row" }, add("heading"), add("paragraph"), add("bullet"),
    h("button", { class: "primary", onclick: () => endEdit(true) }, "Done"),
    h("button", { onclick: () => endEdit(false) }, "Cancel")));
}
function endEdit(save) {
  if (save) {
    S.base = S.editing.map((b) => ({ type: b.type, text: b.text.trim() })).filter((b) => b.text);
    S.tokens = []; S.tpl = null; $("#tpl").value = "";
    setStatus("Edits kept. New gestures are added after this text.");
  }
  S.editing = null; $("#editor").hidden = true; $("#preview").hidden = false; $("#btn-edit").disabled = false;
  refresh();
}
$("#btn-edit").onclick = startEdit;

/* ---------- auto-save ---------- */
const DRAFT = "gesturedoc.draft";
function saveDraft() {
  try {
    localStorage.setItem(DRAFT, JSON.stringify({ tokens: S.tokens, base: S.base, tpl: S.tpl ? { id: S.tpl.id, idx: S.tpl.idx } : null,
      title: $("#doc-title").value, author: $("#doc-author").value, lang: lang(), stats: S.stats }));
  } catch { /* storage full or blocked: auto-save is optional */ }
}
function restoreDraft() {
  try {
    const d = JSON.parse(localStorage.getItem(DRAFT) || "null");
    if (!d) return;
    if (d.lang && S.langs[d.lang]) $("#lang").value = d.lang;
    $("#doc-title").value = d.title || $("#doc-title").value; $("#doc-author").value = d.author || "";
    S.tokens = Array.isArray(d.tokens) ? d.tokens : []; S.base = Array.isArray(d.base) ? d.base : [];
    S.stats = d.stats || S.stats;
    const t = d.tpl && S.templates.find((x) => x.id === d.tpl.id);
    S.tpl = t ? { id: t.id, sections: t.sections, idx: Math.min(d.tpl.idx || 0, t.sections.length - 1) } : null;
    renderTemplates();
    if (S.tokens.length || S.base.length) setStatus("Restored your last document. Use New / clear to start again.");
  } catch { /* damaged draft: ignore it */ }
}

/* ---------- init ---------- */
const APP_VERSION = "3.4";   // must match the backend version in backend/main.py
(async () => {
  try {
    const health = await getJSON("/health");
    if (health.demo) { document.body.classList.add("demo"); setStatus("Public demo: recording and training are switched off."); }
    if (health.version !== APP_VERSION) setStatus("This page is out of date. Press Ctrl+Shift+R to reload it.", true);
    renderLanguages(await getJSON("/languages"));
    if ("speechSynthesis" in window) speechSynthesis.getVoices();   // starts loading the voice list
    renderDatasetInfo(await getJSON("/datasets"));
    S.gestures = await getJSON("/gestures"); S.counts = await getJSON("/samples/summary");
    S.templates = await getJSON("/templates"); renderTemplates(); restoreDraft();
    renderGestures(); renderPalette(); refresh();
    renderMetrics(await getJSON("/metrics"));
  } catch (e) { setStatus("Cannot reach backend: " + e.message, true); }
})();
