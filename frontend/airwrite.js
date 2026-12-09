// Air writing: draw the letters A-Z in the air with the index finger.
//
// Pen down  = only the index finger is up (middle finger curled). Anything else = pen up, so no
//             special hand gesture is needed and the other hand is not needed at all.
// A letter ends after COMMIT_MS with the pen up; it can have several strokes (E, F, H, T ...).
// A space is added after WORD_MS more of idle time after a letter.
//
// Recognition: the drawn strokes are normalised to a box, drawn on a small grid, blurred, and
// compared with the same picture of each letter's template strokes (correlation). Stroke order,
// direction and speed do not matter. Confidence is a softmax over the letter scores, so a letter
// that looks like two letters (e.g. O and Q) gets a low confidence and is flagged for review.

const N = 24;                      // grid size
const COMMIT_MS = 1000, WORD_MS = 2500;
const MIN_STEP = 0.004;            // ignore finger movements smaller than this (frame width units)
const MIN_SIZE = 0.05;             // a drawing smaller than this is noise, not a letter
const TEMPERATURE = 0.12;          // softmax temperature for confidence

const arc = (cx, cy, rx, ry, a0, a1, n = 14) => Array.from({ length: n + 1 }, (_, i) => {
  const t = ((a0 + ((a1 - a0) * i) / n) * Math.PI) / 180;
  return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)];
});
const P = (x, y) => [[x, y]];
const cat = (...parts) => [].concat(...parts);

// Template strokes in a unit box (x right, y down). Several strokes per letter where needed.
export const TEMPLATES = {
  A: [[[0, 1], [0.5, 0], [1, 1]], [[0.2, 0.65], [0.8, 0.65]]],
  B: [[[0, 0], [0, 1]], cat(P(0, 0), arc(0.45, 0.25, 0.45, 0.25, -90, 90), P(0, 0.5)), cat(P(0, 0.5), arc(0.5, 0.75, 0.5, 0.25, -90, 90), P(0, 1))],
  C: [arc(0.5, 0.5, 0.5, 0.5, -40, -320, 20)],
  D: [[[0, 0], [0, 1]], cat(P(0, 0), arc(0.45, 0.5, 0.55, 0.5, -90, 90), P(0, 1))],
  E: [[[1, 0], [0, 0], [0, 1], [1, 1]], [[0, 0.5], [0.8, 0.5]]],
  F: [[[1, 0], [0, 0], [0, 1]], [[0, 0.5], [0.7, 0.5]]],
  G: [cat(arc(0.5, 0.5, 0.5, 0.5, -40, -330, 20), P(0.97, 0.55), P(0.55, 0.55))],
  H: [[[0, 0], [0, 1]], [[1, 0], [1, 1]], [[0, 0.5], [1, 0.5]]],
  I: [[[0.5, 0], [0.5, 1]]],
  J: [cat(P(0.8, 0), P(0.8, 0.7), arc(0.5, 0.7, 0.3, 0.3, 0, 180, 10))],
  K: [[[0, 0], [0, 1]], [[1, 0], [0, 0.55], [1, 1]]],
  L: [[[0, 0], [0, 1], [1, 1]]],
  M: [[[0, 1], [0, 0], [0.5, 0.6], [1, 0], [1, 1]]],
  N: [[[0, 1], [0, 0], [1, 1], [1, 0]]],
  O: [arc(0.5, 0.5, 0.5, 0.5, -90, 270, 24)],
  P: [cat(P(0, 1), P(0, 0), arc(0.5, 0.27, 0.5, 0.27, -90, 90), P(0, 0.54))],
  Q: [arc(0.5, 0.5, 0.5, 0.5, -90, 270, 24), [[0.6, 0.65], [1, 1]]],
  R: [cat(P(0, 1), P(0, 0), arc(0.5, 0.25, 0.5, 0.25, -90, 90), P(0, 0.5)), [[0.4, 0.5], [1, 1]]],
  S: [cat(arc(0.5, 0.25, 0.5, 0.25, -30, -270, 14), arc(0.5, 0.75, 0.5, 0.25, -90, 150, 14))],
  T: [[[0, 0], [1, 0]], [[0.5, 0], [0.5, 1]]],
  U: [cat(P(0, 0), P(0, 0.65), arc(0.5, 0.65, 0.5, 0.35, 180, 0, 14), P(1, 0))],
  V: [[[0, 0], [0.5, 1], [1, 0]]],
  W: [[[0, 0], [0.25, 1], [0.5, 0.4], [0.75, 1], [1, 0]]],
  X: [[[0, 0], [1, 1]], [[1, 0], [0, 1]]],
  Y: [[[0, 0], [0.5, 0.5], [1, 0]], [[0.5, 0.5], [0.5, 1]]],
  Z: [[[0, 0], [1, 0], [0, 1], [1, 1]]],
};
export const LETTERS = Object.keys(TEMPLATES);

/* ---------- recognition: point-cloud matching (greedy cloud distance, like the $P recogniser) ---------- */
const CLOUD = 32;                  // points per drawing
function bbox(strokes) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of strokes) for (const [x, y] of s) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0 };
}
function resample(stroke, n) {      // n points spread evenly along one stroke
  if (stroke.length < 2 || n < 2) return Array.from({ length: Math.max(n, 1) }, () => stroke[0]);
  const len = [0]; for (let i = 1; i < stroke.length; i++) len.push(len[i - 1] + Math.hypot(stroke[i][0] - stroke[i - 1][0], stroke[i][1] - stroke[i - 1][1]));
  const total = len[len.length - 1] || 1, out = []; let j = 1;
  for (let k = 0; k < n; k++) {
    const d = (total * k) / (n - 1);
    while (j < stroke.length - 1 && len[j] < d) j++;
    const seg = len[j] - len[j - 1] || 1, f = Math.min(1, Math.max(0, (d - len[j - 1]) / seg));
    out.push([stroke[j - 1][0] + (stroke[j][0] - stroke[j - 1][0]) * f, stroke[j - 1][1] + (stroke[j][1] - stroke[j - 1][1]) * f]);
  }
  return out;
}
function cloud(strokes) {
  const b = bbox(strokes), size = Math.max(b.w, b.h) || 1;
  // scale width and height to fit a unit box; thin shapes (I) keep a minimum width so they are not stretched
  const w = Math.max(b.w, 0.25 * size), h = Math.max(b.h, 0.25 * size), cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
  const norm = strokes.filter((s) => s.length).map((s) => s.map(([x, y]) => [(x - cx) / w, (y - cy) / h]));
  const lens = norm.map((s) => { let l = 0; for (let i = 1; i < s.length; i++) l += Math.hypot(s[i][0] - s[i - 1][0], s[i][1] - s[i - 1][1]); return l; });
  const total = lens.reduce((a, x) => a + x, 0) || 1;
  const counts = lens.map((l) => Math.max(2, Math.round((CLOUD * l) / total)));
  let diff = CLOUD - counts.reduce((a, x) => a + x, 0), big = counts.indexOf(Math.max(...counts));
  counts[big] = Math.max(2, counts[big] + diff);
  const pts = norm.flatMap((s, i) => resample(s, counts[i]));
  while (pts.length < CLOUD) pts.push(pts[pts.length - 1]);
  return pts.slice(0, CLOUD);
}
function cloudDistance(a, b, start) {   // greedy matching; points matched earlier count more
  const n = a.length, used = new Array(n).fill(false); let sum = 0, i = start;
  do {
    let min = Infinity, idx = -1;
    for (let j = 0; j < n; j++) if (!used[j]) { const d = Math.hypot(a[i][0] - b[j][0], a[i][1] - b[j][1]); if (d < min) { min = d; idx = j; } }
    used[idx] = true; sum += (1 - ((i - start + n) % n) / n) * min; i = (i + 1) % n;
  } while (i !== start);
  return sum;
}
function distance(a, b) {
  const step = Math.floor(Math.sqrt(a.length)); let best = Infinity;
  for (let s = 0; s < a.length; s += step) best = Math.min(best, cloudDistance(a, b, s), cloudDistance(b, a, s));
  return best;
}
function straightLine(strokes) {        // PCA: all points on (almost) one line? returns { upright } or null
  if (strokes.length !== 1 || strokes[0].length < 3) return null;
  const pts = strokes[0], n = pts.length;
  const mx = pts.reduce((a, p) => a + p[0], 0) / n, my = pts.reduce((a, p) => a + p[1], 0) / n;
  let sxx = 0, syy = 0, sxy = 0;
  for (const [x, y] of pts) { sxx += (x - mx) ** 2; syy += (y - my) ** 2; sxy += (x - mx) * (y - my); }
  const tr = sxx + syy, det = sxx * syy - sxy * sxy, disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
  const l1 = tr / 2 + disc, l2 = tr / 2 - disc;
  if (l1 <= 0 || l2 / l1 > 0.012) return null;
  const angle = 0.5 * Math.atan2(2 * sxy, sxx - syy);                    // direction of the line
  const fromVertical = Math.abs(Math.abs(angle) - Math.PI / 2) * 180 / Math.PI;
  return { upright: fromVertical < 40 };
}
let templateClouds = null;
/** strokes: array of strokes, each an array of [x, y] in "square" units (x right, y down).
 *  Returns the best letters, most likely first: [{ ch, label, distance, confidence }] */
export function recognize(strokes, top = 3) {
  templateClouds ||= Object.fromEntries(LETTERS.map((c) => [c, cloud(TEMPLATES[c])]));
  const line = straightLine(strokes);
  if (line) {   // one straight stroke can only be an I (slanted or not); a flat line is not a letter
    const rest = LETTERS.filter((c) => c !== "I").slice(0, top - 1).map((ch) => ({ ch, label: "air_" + ch, distance: 9, confidence: 0.01 }));
    return [{ ch: "I", label: "air_I", distance: 0, confidence: line.upright ? 0.97 : 0.5 }, ...rest];
  }
  const q = cloud(strokes);
  const ds = LETTERS.map((c) => [c, distance(q, templateClouds[c])]);
  const mn = Math.min(...ds.map((d) => d[1])), es = ds.map(([c, d]) => [c, d, Math.exp(-(d - mn) / TEMPERATURE)]);
  const sum = es.reduce((a, e) => a + e[2], 0);
  return es.sort((a, b) => a[1] - b[1]).slice(0, top)
    .map(([ch, distance, e]) => ({ ch, label: "air_" + ch, distance, confidence: e / sum }));
}
/* ---------- pen up / down and letter timing ---------- */
export function isPointing(lm) {
  const d = (i, j) => Math.hypot(lm[i].x - lm[j].x, lm[i].y - lm[j].y);
  const indexUp = d(8, 0) > 1.3 * d(6, 0);          // fingertip much further from the wrist than the middle joint
  const middleCurled = d(12, 0) < 1.15 * d(10, 0);
  return indexUp && middleCurled;
}

export class AirWriter {
  constructor() { this.reset(); }
  reset() { this.strokes = []; this.cur = null; this.last = null; this.idleSince = null; this.letterAt = null; this.spaceDone = true; this.pen = false; }
  /** lm: the 21 landmarks of one hand ({x, y} in 0..1) or null; now: ms; aspect: image height / width.
   *  Returns events: { type: "letter", ch, confidence, top } or { type: "space" } */
  update(lm, now, aspect = 0.75) {
    const events = [];
    this.pen = !!lm && isPointing(lm);
    if (this.pen) {
      const raw = [1 - lm[8].x, lm[8].y * aspect];           // mirrored like the screen, square units
      const p = this.last ? [0.6 * raw[0] + 0.4 * this.last[0], 0.6 * raw[1] + 0.4 * this.last[1]] : raw;
      if (!this.cur) { this.cur = []; this.strokes.push(this.cur); }
      if (!this.last || Math.hypot(p[0] - this.last[0], p[1] - this.last[1]) >= MIN_STEP) { this.cur.push(p); this.last = p; }
      this.idleSince = null; this.letterAt = null;
      return events;
    }
    this.cur = null; this.last = null;
    if (this.idleSince === null) this.idleSince = now;
    const idle = now - this.idleSince;
    if (this.strokes.length && idle >= COMMIT_MS) {
      const strokes = this.strokes; this.strokes = [];
      const b = bbox(strokes), points = strokes.reduce((n, s) => n + s.length, 0);
      if (points >= 8 && Math.max(b.w, b.h) >= MIN_SIZE) {
        const top = recognize(strokes);
        events.push({ type: "letter", ch: top[0].ch, confidence: top[0].confidence, top });
        this.letterAt = now; this.spaceDone = false;
      }
    } else if (!this.strokes.length && this.letterAt !== null && !this.spaceDone && now - this.letterAt >= WORD_MS) {
      events.push({ type: "space" }); this.spaceDone = true;
    }
    return events;
  }
}
