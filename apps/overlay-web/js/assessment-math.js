/**
 * Pure helpers for the v2 assessment views (confidence ring, signal timeline, holographic cue
 * sphere, pulse trace). No DOM here, so node --test can cover them (tests/web/).
 */

// ── Confidence ring: a 270° gauge that opens at the bottom ───────────────────────────────
export const RING_START = (3 * Math.PI) / 4;   // 135°, lower left
export const RING_SWEEP = (3 * Math.PI) / 2;   // 270°

const clamp01 = (v) => Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));

/** Angles (radians, canvas convention) for the score dot and its uncertainty band. */
export function ringArcs(risk, interval) {
  const r = clamp01(risk);
  let [lo, hi] = Array.isArray(interval) && interval.length === 2 ? interval : [r, r];
  lo = clamp01(Math.min(lo, r));
  hi = clamp01(Math.max(hi, r));
  const at = (v) => RING_START + RING_SWEEP * v;
  return { value: at(r), bandStart: at(lo), bandEnd: at(hi), start: RING_START, end: RING_START + RING_SWEEP };
}

/** Level -> palette key. Never red unless several channels moved together ("strong"). */
export function levelTone(level) {
  return { calibrating: "blue", baseline: "green", elevated: "orange", strong: "red" }[level] || "gray";
}

/** Human text for the band, e.g. "40 to 72%". */
export function bandText(interval) {
  if (!Array.isArray(interval) || interval.length !== 2) return "";
  const lo = Math.round(clamp01(interval[0]) * 100);
  const hi = Math.round(clamp01(interval[1]) * 100);
  return lo === 0 && hi === 100 ? "Not enough data yet" : `${lo} to ${hi}%`;
}

// ── Timeline: fixed-span ring buffer of consensus snapshots ───────────────────────────────
export class SeriesBuffer {
  constructor(spanMs = 60000, maxPoints = 2400) {
    this.spanMs = spanMs;
    this.maxPoints = maxPoints;
    this.items = [];
  }

  push(ts, item) {
    if (!Number.isFinite(ts)) return;
    const last = this.items[this.items.length - 1];
    if (last && ts < last.ts) this.items = [];          // clock restart (new session)
    this.items.push({ ts, ...item });
    const cutoff = ts - this.spanMs;
    let i = 0;
    while (i < this.items.length && this.items[i].ts < cutoff) i += 1;
    if (i) this.items.splice(0, i);
    if (this.items.length > this.maxPoints) this.items.splice(0, this.items.length - this.maxPoints);
  }

  get latest() { return this.items[this.items.length - 1] || null; }

  /** Map items to screen x for a window ending at `now`. */
  xOf(ts, now, width) {
    return width - ((now - ts) / this.spanMs) * width;
  }

  /** Polyline points for a numeric key (null values break the line into segments). */
  segments(key, now, width, height, { min = 0, max = 1 } = {}) {
    const out = [];
    let cur = [];
    for (const it of this.items) {
      const v = it[key];
      if (v == null || !Number.isFinite(v)) {
        if (cur.length) out.push(cur);
        cur = [];
        continue;
      }
      const y = height - ((Math.max(min, Math.min(max, v)) - min) / (max - min || 1)) * height;
      cur.push([this.xOf(it.ts, now, width), y]);
    }
    if (cur.length) out.push(cur);
    return out;
  }
}

/** Compact a consensus payload into one timeline sample. */
export function timelineSample(c) {
  const a = (c && c.assessment) || {};
  const fams = {};
  for (const f of (c && c.families) || []) fams[f.name] = f.online ? (f.vote ? 1 : clamp01(f.activity)) : null;
  return {
    status: c && c.status,
    risk: c && c.status === "CALIBRATING" ? null : clamp01(c && c.risk),
    lo: a.risk_interval ? a.risk_interval[0] : null,
    hi: a.risk_interval ? a.risk_interval[1] : null,
    bpm: c && c.physio && Number.isFinite(c.physio.bpm) ? c.physio.bpm : null,
    fams,
    flag: !!(c && c.flag),
  };
}

// ── Holographic sphere ─────────────────────────────────────────────────────────────────────
/** n points spread evenly over a unit sphere (golden-angle spiral). */
export function fibonacciSphere(n) {
  const pts = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i += 1) {
    const y = n === 1 ? 0 : 1 - (i / (n - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const th = golden * i;
    pts.push([Math.cos(th) * r, y, Math.sin(th) * r]);
  }
  return pts;
}

/** Rotate around Y (yaw) then X (pitch). */
export function rotate([x, y, z], yaw, pitch) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const x1 = x * cy + z * sy;
  const z1 = -x * sy + z * cy;
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  return [x1, y * cp - z1 * sp, y * sp + z1 * cp];
}

/** Perspective projection; returns screen x, y, a scale factor and depth (z, toward viewer +). */
export function project([x, y, z], radius, cx, cy, distance = 3.2) {
  const s = distance / (distance - z);
  return { x: cx + x * radius * s, y: cy - y * radius * s, scale: s, depth: z };
}

/** Lay cues out on the sphere grouped by family so each channel owns a band of latitude. */
export function sphereLayout(rows, familyOrder = ["visual", "audio", "physio", "linguistic"]) {
  const sorted = [...(rows || [])].sort((a, b) => {
    const fa = familyOrder.indexOf(a.family), fb = familyOrder.indexOf(b.family);
    return (fa < 0 ? 99 : fa) - (fb < 0 ? 99 : fb) || String(a.cue_id).localeCompare(String(b.cue_id));
  });
  const pts = fibonacciSphere(sorted.length);
  return sorted.map((r, i) => ({ cue_id: r.cue_id, family: r.family, pos: pts[i] }));
}

/** 0..1 glow for a cue row: shaped z relative to the firing threshold. */
export function cueGlow(row, threshold = 2) {
  if (!row || !row.online) return 0;
  const z = Number.isFinite(row.z) ? row.z : 0;
  return clamp01(z / (threshold * 1.5));
}

// ── Pulse trace ────────────────────────────────────────────────────────────────────────────
export function pulsePath(wave, width, height, pad = 2) {
  if (!Array.isArray(wave) || wave.length < 2) return [];
  const n = wave.length;
  return wave.map((v, i) => [
    pad + (i / (n - 1)) * (width - 2 * pad),
    height / 2 - clamp01((Number(v) + 1) / 2) * (height - 2 * pad) + (height - 2 * pad) / 2,
  ]);
}
