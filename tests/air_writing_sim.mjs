import { TEMPLATES, LETTERS, AirWriter, recognize } from "../frontend/airwrite.js";

let seed = 12345;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());
const aspect = 0.75;

// densify a stroke the way a finger moving at ~30 fps would produce points
function densify(stroke, step = 0.02) {
  const out = [];
  for (let i = 1; i < stroke.length; i++) {
    const [ax, ay] = stroke[i - 1], [bx, by] = stroke[i], n = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / step));
    for (let k = 0; k < n; k++) out.push([ax + ((bx - ax) * k) / n, ay + ((by - ay) * k) / n]);
  }
  out.push(stroke.at(-1));
  return out;
}
// a hand-drawn version of a template: stretch, slant, tilt, wobble, jitter, sloppy ends
function drawn(ch, level = 1) {
  const sx = 0.7 + 0.6 * rnd(), sy = 0.8 + 0.4 * rnd(), shear = (rnd() - 0.5) * 0.5 * level, rot = (rnd() - 0.5) * 0.4 * level;
  const size = 0.25 + 0.15 * rnd();
  const wob = [rnd() * 6, rnd() * 6];
  return TEMPLATES[ch].map((s) => densify(s).map(([u, v]) => {
    let x = (u - 0.5) * sx, y = (v - 0.5) * sy; x += shear * y;
    const xr = x * Math.cos(rot) - y * Math.sin(rot), yr = x * Math.sin(rot) + y * Math.cos(rot);
    return [0.5 + size * xr + 0.012 * level * Math.sin(wob[0] + 7 * v) + 0.006 * level * gauss(),
            (0.45 + size * yr + 0.012 * level * Math.sin(wob[1] + 7 * u) + 0.006 * level * gauss())];
  }));
}
// 21 landmarks for a pointing hand whose fingertip is at view position (vx, vy_square_units)
function hand(vx, vy, pointing) {
  const lm = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  lm[0] = { x: 0.5, y: 0.9, z: 0 };
  const tip = { x: 1 - vx, y: vy / aspect };                         // raw camera coordinates (not mirrored)
  if (pointing) {
    lm[8] = tip;
    lm[6] = { x: 0.5 + 0.55 * (tip.x - 0.5), y: 0.9 + 0.55 * (tip.y - 0.9) };
    lm[10] = { x: 0.52, y: 0.7 }; lm[12] = { x: 0.52, y: 0.78 };      // middle finger curled
  } else {                                                          // open or other hand shape
    lm[6] = { x: 0.5, y: 0.7 }; lm[8] = { x: 0.5, y: 0.45 }; lm[10] = { x: 0.52, y: 0.68 }; lm[12] = { x: 0.52, y: 0.4 };
  }
  return lm;
}
// run a whole letter through the writer: strokes drawn with pen up between them, then wait
function write(writer, strokes, t0) {
  let t = t0; const events = [];
  const feed = (lm) => { events.push(...writer.update(lm, t, aspect)); t += 33; };
  for (const s of strokes) {
    for (const [x, y] of s) feed(hand(x, y, true));
    for (let i = 0; i < 6; i++) feed(hand(0.5, 0.5, false));          // pen up between strokes (0.2 s)
  }
  for (let i = 0; i < 40; i++) feed(null);                           // hand leaves, letter ends after 1 s
  return { events, t };
}

const level = Number(process.argv[2] || 1), trials = Number(process.argv[3] || 20);
const confusion = {}; let ok = 0, total = 0, okTop3 = 0, confOk = 0, confBad = 0, nOk = 0, nBad = 0, lowOk = 0, lowBad = 0;
const per = {};
for (const ch of LETTERS) {
  let good = 0;
  for (let k = 0; k < trials; k++) {
    const w = new AirWriter(); const { events } = write(w, drawn(ch, level), 0);
    const e = events.find((x) => x.type === "letter");
    total++;
    if (!e) { (confusion[ch + "->none"] = (confusion[ch + "->none"] || 0) + 1); continue; }
    if (e.ch === ch) { ok++; good++; confOk += e.confidence; nOk++; if (e.confidence < 0.9) lowOk++; }
    else { (confusion[ch + "->" + e.ch] = (confusion[ch + "->" + e.ch] || 0) + 1); confBad += e.confidence; nBad++; if (e.confidence < 0.9) lowBad++; }
    if (e.top.some((t) => t.ch === ch)) okTop3++;
  }
  per[ch] = good / trials;
}
console.log(`distortion level ${level}: top-1 ${(100 * ok / total).toFixed(1)}%  top-3 ${(100 * okTop3 / total).toFixed(1)}%  (${total} letters)`);
console.log("mean confidence when right", (confOk / nOk).toFixed(2), " when wrong", (confBad / Math.max(1, nBad)).toFixed(2));
console.log(`flagged for review (<90%): ${(100 * lowOk / Math.max(1, nOk)).toFixed(0)}% of correct, ${(100 * lowBad / Math.max(1, nBad)).toFixed(0)}% of wrong letters`);
console.log("worst letters:", Object.entries(per).filter(([, v]) => v < 0.9).map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(", ") || "none below 90%");
console.log("top confusions:", Object.entries(confusion).sort((a, b) => b[1] - a[1]).slice(0, 10).map(([k, v]) => `${k} x${v}`).join(", "));

// timing: letter, then a space after idle, and pen-up noise is not a letter
const w = new AirWriter(); let r = write(w, drawn("H", 1), 0); const ev = [...r.events];
for (let i = 0; i < 120; i++) { ev.push(...w.update(null, r.t, aspect)); r.t += 33; }
console.log("events after H + 4 s idle:", ev.map((e) => e.type === "letter" ? "letter " + e.ch : e.type).join(", "));
const w2 = new AirWriter(); const tiny = [[[0.5, 0.5], [0.505, 0.5], [0.51, 0.5], [0.5, 0.505]]];
console.log("tiny jitter ignored:", write(w2, tiny, 0).events.length === 0);
