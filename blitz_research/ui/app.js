// 1920x1080 analysis view. Every number drawn comes straight from analysis.json through num(), which
// also records it so the render can check that each one exists in the JSON.
import { Pane } from './vendor/tweakpane.min.js';

const W = 1920, H = 1080;
const C = {
  bg: '#1b1c1f', panel: '#24262a', edge: '#34373c', text: '#e6e8eb', dim: '#8a9098', faint: '#4a4e55',
  stress: '#f2a93b', pitch: '#4fc3f7', loud: '#9ccc65', smile: '#f48fb1', lips: '#ce93d8', gaze: '#80cbc4',
  brow: '#ffd54f', flag: '#ef5350', subject: '#64b5f6', asker: '#a1887f', neutral: '#455a64', critical: '#6d4c41',
};
const MON = { x: 24, y: 24, w: 1008, h: 567 };
const CLOSE = { x: 1048, y: 24, w: 520, h: 567 };
const RIGHT = { x: 1584, y: 24, w: 312 };
const LANES = { x: 24, y: 608, w: 1544, h: 448, label: 150 };
const WINDOW_S = 40;

const printed = [];
const canvas = document.getElementById('c');
const g = canvas.getContext('2d');
let A, mesh, conn, spec, fps, n, frameCache = new Map();

function num(v) {               // print a JSON value as stored; null shows "unclear"
  if (v === null || v === undefined || Number.isNaN(v)) return 'unclear';
  printed.push(v);
  return String(v);
}
function gridIndex(t) { return Math.max(0, Math.min(A.timeline.t.length - 1, Math.floor(t / A.timeline.step + 1e-6))); }
function frameIndex(t) { return Math.max(0, Math.min(n - 1, Math.round(t * fps))); }

async function load() {
  A = await (await fetch('/run/analysis.json')).json();
  conn = await (await fetch('/run/connections.json')).json();
  const buf = await (await fetch('/run/' + A.mesh.file)).arrayBuffer();
  mesh = new Float32Array(buf);
  fps = A.video.fps; n = A.video.frames;
  spec = await loadImage('/run/' + A.spectrogram.file);
  buildPane();
}
function loadImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
}
async function frameImage(i) {
  if (frameCache.has(i)) return frameCache.get(i);
  const im = await loadImage(`/run/frames/${String(i + 1).padStart(6, '0')}.jpg`);
  frameCache.set(i, im);
  if (frameCache.size > 90) frameCache.delete(frameCache.keys().next().value);
  return im;
}
function pt(fi, k) { const o = (fi * 478 + k) * 2; return [mesh[o], mesh[o + 1]]; }
function hasFace(fi) { return Number.isFinite(mesh[fi * 478 * 2]); }

// ---------- Tweakpane readouts (right column)
const live = { stress: '', pitch: '', loud: '', smile: '', lips: '', gaze: '' };
let pane;
function buildPane() {
  pane = new Pane({ container: document.getElementById('pane'), title: 'Live readings' });
  const f = pane;
  f.addBinding(live, 'stress', { readonly: true, label: 'stress 0-100' });
  f.addBinding(live, 'pitch', { readonly: true, label: 'pitch Hz' });
  f.addBinding(live, 'loud', { readonly: true, label: 'loudness dB' });
  f.addBinding(live, 'smile', { readonly: true, label: 'smile AU12' });
  f.addBinding(live, 'lips', { readonly: true, label: 'lips AU24' });
  f.addBinding(live, 'gaze', { readonly: true, label: 'gaze down' });
}

// ---------- helpers
function panel(r, title) {
  g.fillStyle = C.panel; g.fillRect(r.x, r.y, r.w, r.h);
  g.strokeStyle = C.edge; g.lineWidth = 1; g.strokeRect(r.x + 0.5, r.y + 0.5, r.w - 1, r.h - 1);
  if (title) { g.fillStyle = C.dim; g.font = '13px DejaVu Sans, sans-serif'; g.fillText(title, r.x + 10, r.y + 18); }
}
function text(s, x, y, color = C.text, font = '14px DejaVu Sans, sans-serif', align = 'left') {
  g.fillStyle = color; g.font = font; g.textAlign = align; g.fillText(s, x, y); g.textAlign = 'left';
}
function series(arr, t0, t1, x, y, w, h, lo, hi, color, width = 1.5) {
  const step = A.timeline.step;
  g.strokeStyle = color; g.lineWidth = width; g.beginPath();
  let pen = false;
  for (let i = Math.max(0, Math.floor(t0 / step)); i <= Math.min(arr.length - 1, Math.ceil(t1 / step)); i++) {
    const v = arr[i];
    if (v === null) { pen = false; continue; }
    const px = x + (i * step - t0) / (t1 - t0) * w;
    const py = y + h - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * h;
    if (pen) g.lineTo(px, py); else g.moveTo(px, py);
    pen = true;
  }
  g.stroke();
}
function finiteRange(arr, pad = 0.05) {
  let lo = Infinity, hi = -Infinity;
  for (const v of arr) if (v !== null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  if (!Number.isFinite(lo)) return [0, 1];
  if (hi - lo < 1e-6) hi = lo + 1;
  const p = (hi - lo) * pad; return [lo - p, hi + p];
}

// ---------- program monitor
function drawMonitor(img, ts, seg) {
  panel(MON);
  const s = Math.min(MON.w / A.video.width, MON.h / A.video.height);
  const vw = A.video.width * s, vh = A.video.height * s;
  const vx = MON.x + (MON.w - vw) / 2, vy = MON.y + (MON.h - vh) / 2;
  g.drawImage(img, vx, vy, vw, vh);
  // subject box from the smoothed mesh
  const fi = frameIndex(ts);
  if (hasFace(fi)) {
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let k = 0; k < 478; k++) { const [x, y] = pt(fi, k); x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
    g.strokeStyle = C.subject; g.setLineDash([6, 4]); g.lineWidth = 1.5;
    g.strokeRect(vx + x0 * s - 6, vy + y0 * s - 6, (x1 - x0) * s + 12, (y1 - y0) * s + 12); g.setLineDash([]);
    text('SUBJECT', vx + x0 * s - 6, vy + y0 * s - 12, C.subject, '12px DejaVu Sans, sans-serif');
  }
  // time and edit speed
  const gi = gridIndex(ts);
  g.fillStyle = 'rgba(0,0,0,0.55)'; g.fillRect(MON.x + 10, MON.y + 10, 270, 30);
  text(`t ${num(A.timeline.t[gi])} s`, MON.x + 20, MON.y + 31, C.text, '16px DejaVu Sans Mono, monospace');
  const label = { play: '', rewind: 'REWIND', slow: 'SLOW', forward: 'FORWARD' }[seg.kind];
  if (label) {
    g.fillStyle = seg.kind === 'slow' ? C.flag : '#455a64';
    g.fillRect(MON.x + MON.w - 210, MON.y + 10, 200, 30);
    text(`${label} ${num(seg.speed)}x`, MON.x + MON.w - 110, MON.y + 31, C.text, 'bold 16px DejaVu Sans, sans-serif', 'center');
  }
  drawSubtitles(ts, vx, vy + vh, vw);
}

function drawSubtitles(ts, x, bottom, w) {
  const words = A.words || [];
  if (!words.length) {
    g.fillStyle = 'rgba(0,0,0,0.6)'; g.fillRect(x + w / 2 - 170, bottom - 46, 340, 32);
    text('transcript unclear', x + w / 2, bottom - 24, C.dim, '17px DejaVu Sans, sans-serif', 'center');
    return;
  }
  // current word, then the run of words around it from the same speaker
  let cur = -1;
  for (let i = 0; i < words.length; i++) if (words[i].start <= ts + 1e-6) cur = i; else break;
  if (cur < 0 || ts - words[cur].end > 1.5) return;
  let a = cur, b = cur;
  while (a > 0 && cur - a < 7 && words[a - 1].speaker === words[cur].speaker && words[a].start - words[a - 1].end < 1.0) a--;
  while (b < words.length - 1 && b - cur < 4 && words[b + 1].speaker === words[cur].speaker && words[b + 1].start - words[b].end < 1.0) b++;
  g.font = '24px DejaVu Sans, sans-serif';
  const parts = [];
  for (let i = a; i <= b; i++) parts.push({ s: words[i].w + (words[i].clear ? '' : ' (unclear)'), on: i === cur, said: i <= cur });
  const total = parts.reduce((m, p) => m + g.measureText(p.s + ' ').width, 0);
  let px = x + (w - total) / 2;
  g.fillStyle = 'rgba(0,0,0,0.62)'; g.fillRect(px - 12, bottom - 52, total + 24, 40);
  const who = words[cur].speaker === 'subject' ? C.subject : C.asker;
  g.fillStyle = who; g.fillRect(px - 12, bottom - 52, 4, 40);
  for (const p of parts) {
    g.fillStyle = p.on ? C.stress : p.said ? C.text : C.faint;
    g.fillText(p.s, px, bottom - 24); px += g.measureText(p.s + ' ').width;
  }
}

// ---------- face close-up
const zoomState = { cx: null, cy: null };
function drawCloseup(img, ts) {
  panel(CLOSE, 'Face close-up');
  const fi = frameIndex(ts);
  if (!hasFace(fi)) { text('face unclear', CLOSE.x + CLOSE.w / 2, CLOSE.y + CLOSE.h / 2, C.dim, '20px DejaVu Sans, sans-serif', 'center'); return; }
  const monScale = Math.min(MON.w / A.video.width, MON.h / A.video.height);
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (let k = 0; k < 478; k++) { const [x, y] = pt(fi, k); x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  const faceH = (y1 - y0) * monScale;
  const zoom = Math.max(3, Math.min(4, (0.7 * CLOSE.h) / Math.max(faceH, 1)));   // 3x to 4x of the monitor
  const s = monScale * zoom;
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  zoomState.cx = cx; zoomState.cy = cy;
  const ox = CLOSE.x + CLOSE.w / 2 - cx * s, oy = CLOSE.y + CLOSE.h / 2 + 10 - cy * s;
  g.save(); g.beginPath(); g.rect(CLOSE.x + 1, CLOSE.y + 26, CLOSE.w - 2, CLOSE.h - 27); g.clip();
  g.drawImage(img, ox, oy, A.video.width * s, A.video.height * s);
  g.fillStyle = 'rgba(20,22,25,0.35)'; g.fillRect(CLOSE.x, CLOSE.y, CLOSE.w, CLOSE.h);
  const P = k => { const [x, y] = pt(fi, k); return [ox + x * s, oy + y * s]; };
  // 478-point mesh
  g.strokeStyle = 'rgba(200,220,255,0.22)'; g.lineWidth = 0.7; g.beginPath();
  for (const [a, b] of conn.tesselation) { const p = P(a), q = P(b); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); }
  g.stroke();
  g.fillStyle = 'rgba(220,235,255,0.55)';
  for (let k = 0; k < 478; k++) { const p = P(k); g.fillRect(p[0] - 0.8, p[1] - 0.8, 1.6, 1.6); }
  // dashed outlines on brows, eyes and lips
  const outline = (edges, color) => {
    g.strokeStyle = color; g.lineWidth = 2; g.setLineDash([5, 4]); g.beginPath();
    for (const [a, b] of edges) { const p = P(a), q = P(b); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); }
    g.stroke(); g.setLineDash([]);
  };
  outline(conn.left_eyebrow.concat(conn.right_eyebrow), C.brow);
  outline(conn.left_eye.concat(conn.right_eye), C.gaze);
  outline(conn.lips, C.smile);
  // rings on the irises
  for (const ring of [[468, 469, 470, 471, 472], [473, 474, 475, 476, 477]]) {
    const c = P(ring[0]);
    const r = ring.slice(1).reduce((m, k) => { const p = P(k); return m + Math.hypot(p[0] - c[0], p[1] - c[1]); }, 0) / 4;
    g.strokeStyle = C.gaze; g.lineWidth = 2; g.beginPath(); g.arc(c[0], c[1], r, 0, 2 * Math.PI); g.stroke();
    g.beginPath(); g.arc(c[0], c[1], r * 1.6, 0, 2 * Math.PI); g.globalAlpha = 0.4; g.stroke(); g.globalAlpha = 1;
  }
  g.restore();
  // a label with the value next to every signal
  const F = A.frames;
  const act = activeSignals(ts);
  const lab = (k, dx, dy, name, key, val) => {
    const p = P(k);
    const x = Math.max(CLOSE.x + 6, Math.min(CLOSE.x + CLOSE.w - 170, p[0] + dx)), y = Math.max(CLOSE.y + 40, Math.min(CLOSE.y + CLOSE.h - 8, p[1] + dy));
    const on = act.has(key);
    g.strokeStyle = on ? C.flag : 'rgba(230,232,235,0.5)'; g.lineWidth = 1; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(x, y - 5); g.stroke();
    const s2 = `${name} ${num(val)}`;
    g.font = '13px DejaVu Sans Mono, monospace';
    const tw = g.measureText(s2).width;
    g.fillStyle = on ? 'rgba(239,83,80,0.85)' : 'rgba(20,22,25,0.8)'; g.fillRect(x - 4, y - 17, tw + 8, 20);
    text(s2, x, y - 2, C.text, '13px DejaVu Sans Mono, monospace');
  };
  lab(291, 60, 30, 'smile AU12', 'smile_AU12', F.AU12[fi]);
  lab(17, -40, 70, 'lips AU24', 'pressed_lips_AU24', F.AU24[fi]);
  lab(105, -150, -40, 'brows AU4', 'lowered_brows_AU4', F.AU04[fi]);
  lab(334, 40, -60, 'inner brow AU1', 'inner_brow_raise_AU1', F.AU01[fi]);
  lab(145, -170, 10, 'blink AU45', 'blink_AU45', F.blink ? F.blink[fi] : null);
  lab(473, 70, 10, 'gaze down', 'gaze_down', F.gaze_down ? F.gaze_down[fi] : null);
  lab(10, 40, -30, 'head turn deg', 'head_turn', F.head_turn[fi]);
  const micro = (A.micro_expressions || []).find(e => e.start <= ts && ts < e.end);
  if (micro) { g.fillStyle = C.flag; g.fillRect(CLOSE.x + 10, CLOSE.y + CLOSE.h - 34, 240, 24); text(`micro-expression ${micro.type}`, CLOSE.x + 16, CLOSE.y + CLOSE.h - 17, C.text, '13px DejaVu Sans, sans-serif'); }
}
function activeSignals(ts) {
  const s = new Set();
  for (const e of A.events) if (e.start <= ts && ts < Math.max(e.end, e.start + 0.3)) s.add(e.type);
  return s;
}

// ---------- right column: big latency counter + readouts + live graphs
function drawRight(ts) {
  const top = { x: RIGHT.x, y: RIGHT.y, w: RIGHT.w, h: 128 };
  panel(top, 'seconds before answering');
  const gi = gridIndex(ts);
  const v = A.timeline.latency_counter[gi];
  if (v === null) text('no answer pending', top.x + top.w / 2, top.y + 78, C.faint, '18px DejaVu Sans, sans-serif', 'center');
  else text(num(v), top.x + top.w / 2, top.y + 92, C.stress, 'bold 72px DejaVu Sans, sans-serif', 'center');
  const q = (A.questions || []).find(q => q.q_end - 0.05 <= ts && ts < q.a_end + 0.05);
  if (q) text(`question ${num(q.index)} · ${q.kind}`, top.x + top.w / 2, top.y + 118, C.dim, '13px DejaVu Sans, sans-serif', 'center');
  const T = A.timeline;
  live.stress = num(T.stress[gi]); live.pitch = num(T.pitch_hz[gi]); live.loud = num(T.loudness_db[gi]);
  live.smile = num(T.smile[gi]); live.lips = num(T.lips[gi]); live.gaze = num(T.gaze[gi]);
  pane.refresh();
  const gy0 = 196 + document.getElementById('pane').offsetHeight + 12;
  const graphs = [['pitch', T.pitch_hz, C.pitch], ['loudness', T.loudness_db, C.loud], ['smile', T.smile, C.smile],
                  ['lips', T.lips, C.lips], ['gaze', T.gaze, C.gaze], ['stress', T.stress, C.stress]];
  const gh = Math.floor((H - 24 - gy0) / graphs.length);
  graphs.forEach(([name, arr, col], k) => {
    const r = { x: RIGHT.x, y: gy0 + k * gh, w: RIGHT.w, h: gh - 4 };
    panel(r);
    text(name, r.x + 8, r.y + 15, C.dim, '12px DejaVu Sans, sans-serif');
    const [lo, hi] = name === 'stress' ? [0, 100] : finiteRange(arr);
    const t0 = ts - 8, t1 = ts + 2;
    const px0 = r.x + 0.8 * r.w;
    g.save(); g.beginPath(); g.rect(px0, r.y, r.x + r.w - px0, r.h); g.clip();
    g.globalAlpha = 0.3; series(arr, t0, t1, r.x, r.y + 18, r.w, r.h - 22, lo, hi, col, 1.2); g.globalAlpha = 1;
    g.restore();
    g.save(); g.beginPath(); g.rect(r.x, r.y, px0 - r.x, r.h); g.clip();
    series(arr, t0, t1, r.x, r.y + 18, r.w, r.h - 22, lo, hi, col, 1.8);
    g.restore();
    const px = r.x + 0.8 * r.w; g.strokeStyle = C.text; g.globalAlpha = 0.6; g.beginPath(); g.moveTo(px, r.y + 18); g.lineTo(px, r.y + r.h); g.stroke(); g.globalAlpha = 1;
  });
}

// ---------- timeline lanes
function drawLanes(ts, seg) {
  panel(LANES);
  const names = ['video', 'speakers', 'waveform', 'spectrogram', 'face curves', 'edit speed', 'event flags'];
  const heights = [44, 36, 56, 110, 92, 34, 64];
  const x = LANES.x + LANES.label, w = LANES.w - LANES.label - 10;
  const dur = A.video.duration;
  const t0 = Math.max(0, Math.min(ts - WINDOW_S / 2, Math.max(0, dur - WINDOW_S))), t1 = Math.min(dur, t0 + WINDOW_S);
  const X = t => x + (t - t0) / (t1 - t0) * w;
  let y = LANES.y + 6;
  const rows = {};
  names.forEach((nm, i) => {
    rows[nm] = { y, h: heights[i] };
    g.fillStyle = i % 2 ? '#222428' : '#26282c'; g.fillRect(LANES.x + 1, y, LANES.w - 2, heights[i]);
    text(nm, LANES.x + 10, y + heights[i] / 2 + 5, C.dim, '12px DejaVu Sans, sans-serif');
    if (nm === 'spectrogram') text(`to ${num(A.spectrogram.max_hz)} Hz, pitch`, LANES.x + 10, y + heights[i] / 2 + 21, C.pitch, '10px DejaVu Sans, sans-serif');
    if (nm === 'event flags') {
      text('voice', LANES.x + 100, y + 16, C.pitch, '10px DejaVu Sans, sans-serif');
      text('face', LANES.x + 100, y + 44, C.smile, '10px DejaVu Sans, sans-serif');
      text('micro', LANES.x + 100, y + 59, C.brow, '10px DejaVu Sans, sans-serif');
    }
    if (nm === 'face curves') {
      [['AU12', C.smile], ['AU24', C.lips], ['AU4', C.brow], ['AU1', '#ffab91'], ['gaze', C.gaze]].forEach(([l, c], j) =>
        text(l, LANES.x + 100 + (j % 2) * 34, y + 30 + Math.floor(j / 2) * 13, c, '10px DejaVu Sans, sans-serif'));
    }
    y += heights[i] + 2;
  });
  g.save(); g.beginPath(); g.rect(x, LANES.y, w, LANES.h); g.clip();
  // video lane: answers by kind, scene cuts, convergence windows
  let r = rows.video;
  for (const q of A.questions || []) {
    g.fillStyle = q.kind === 'critical' ? C.critical : q.kind === 'neutral' ? C.neutral : '#3a3d42';
    g.fillRect(X(q.q_end), r.y + 4, X(q.a_end) - X(q.q_end), r.h - 8);
    text(`Q${num(q.index)} ${q.kind}`, X(q.q_end) + 4, r.y + 26, C.text, '12px DejaVu Sans, sans-serif');
  }
  for (const c of (A.checks.mesh_jitter.cuts || [])) { g.fillStyle = C.faint; g.fillRect(X(c), r.y, 1, r.h); }
  for (const c of A.convergence_windows) { g.strokeStyle = C.flag; g.lineWidth = 2; g.strokeRect(X(c.start), r.y + 2, Math.max(2, X(c.end) - X(c.start)), r.h - 4); }
  // speakers
  r = rows.speakers;
  for (const q of A.questions || []) {
    g.fillStyle = C.asker; g.fillRect(X(q.q_start), r.y + 6, X(q.q_end) - X(q.q_start), 10);
    g.fillStyle = C.subject; g.fillRect(X(q.first_sound ?? q.a_start), r.y + 20, X(q.a_end) - X(q.first_sound ?? q.a_start), 10);
  }
  // waveform
  r = rows.waveform;
  const wf = A.waveform; g.strokeStyle = '#78909c'; g.lineWidth = 1; g.beginPath();
  for (let i = Math.floor(t0 / wf.step); i < Math.min(wf.min.length, Math.ceil(t1 / wf.step)); i++) {
    const px = X(i * wf.step), mid = r.y + r.h / 2;
    g.moveTo(px, mid + (wf.min[i] ?? 0) * r.h * 0.48); g.lineTo(px, mid + (wf.max[i] ?? 0) * r.h * 0.48);
  }
  g.stroke();
  // spectrogram with pitch
  r = rows['spectrogram'];
  const sx0 = t0 / A.spectrogram.step, sx1 = t1 / A.spectrogram.step;
  g.imageSmoothingEnabled = true; g.globalAlpha = 0.9;
  g.drawImage(spec, sx0, 0, sx1 - sx0, spec.height, x, r.y, w, r.h); g.globalAlpha = 1;
  const pt_ = A.pitch_track; g.fillStyle = C.pitch;
  for (let i = Math.floor((t0 - pt_.t0) / pt_.step); i < Math.min(pt_.hz.length, (t1 - pt_.t0) / pt_.step); i++) {
    const hz = pt_.hz[i]; if (hz === null || i < 0) continue;
    g.fillRect(X(pt_.t0 + i * pt_.step), r.y + r.h - hz / A.spectrogram.max_hz * r.h - 1, 2, 2);
  }
  // face curves
  r = rows['face curves'];
  const fr = A.frames, ff = (key, col) => {
    const arr = fr[key]; if (!arr) return; g.strokeStyle = col; g.lineWidth = 1.4; g.beginPath(); let pen = false;
    for (let i = Math.max(0, Math.floor(t0 * fps)); i < Math.min(arr.length, t1 * fps); i++) {
      const v = arr[i]; if (v === null) { pen = false; continue; }
      const px = X(i / fps), py = r.y + r.h - 4 - Math.min(1, v) * (r.h - 8);
      if (pen) g.lineTo(px, py); else g.moveTo(px, py); pen = true;
    }
    g.stroke();
  };
  ff('AU12', C.smile); ff('AU24', C.lips); ff('AU04', C.brow); ff('AU01', '#ffab91'); ff('gaze_down', C.gaze);
  // edit speed: where each replay happens (source time)
  r = rows['edit speed'];
  for (const s of A.replay.segments) {
    const a = Math.min(s.src_start, s.src_end), b = Math.max(s.src_start, s.src_end);
    if (s.kind === 'play') {
      g.fillStyle = '#3a3d42'; g.fillRect(X(a), r.y + 14, X(b) - X(a), 8);
      if (X(b) - X(a) > 60) text(`${num(s.speed)}x`, Math.max(X(a), x) + 6, r.y + 12, C.dim, '11px DejaVu Sans, sans-serif');
      continue;
    }
    g.fillStyle = s.kind === 'slow' ? C.flag : s.kind === 'rewind' ? '#5c6bc0' : '#26a69a';
    g.globalAlpha = s === seg ? 1 : 0.45; g.fillRect(X(a), r.y + (s.kind === 'slow' ? 4 : s.kind === 'rewind' ? 14 : 24), X(b) - X(a), 8); g.globalAlpha = 1;
  }
  // event flags: voice above, face below
  r = rows['event flags'];
  for (const e of A.events) {
    const yy = e.channel === 'voice' ? r.y + 6 : r.y + 34;
    g.fillStyle = e.channel === 'voice' ? C.pitch : C.smile; g.globalAlpha = e.counts ? 1 : 0.55;
    g.fillRect(X(e.start), yy, Math.max(3, X(e.end) - X(e.start)), 12); g.globalAlpha = 1;
  }
  for (const e of A.micro_expressions || []) { g.fillStyle = C.brow; g.fillRect(X(e.start), r.y + 50, 3, 10); }
  for (const m of A.mismatches || []) { g.fillStyle = C.flag; g.beginPath(); g.arc(X(m.start), r.y + 30, 5, 0, 7); g.fill(); }
  g.restore();
  // playhead
  g.strokeStyle = C.stress; g.lineWidth = 2; g.beginPath(); g.moveTo(X(ts), LANES.y + 2); g.lineTo(X(ts), LANES.y + LANES.h - 2); g.stroke();
}

// ---------- one output frame
function sourceTime(outT) {
  const segs = A.replay.segments;
  for (const s of segs) {
    if ((s.out_start <= outT && outT < s.out_end) || s === segs[segs.length - 1]) {
      const f = Math.min(1, Math.max(0, (outT - s.out_start) / Math.max(1e-9, s.out_end - s.out_start)));
      return [s.src_start + f * (s.src_end - s.src_start), s];
    }
  }
  return [0, segs[0]];
}
window.renderFrame = async function (k, outFps) {
  const [ts, seg] = sourceTime(k / outFps);
  const img = await frameImage(frameIndex(ts));
  g.fillStyle = C.bg; g.fillRect(0, 0, W, H);
  drawMonitor(img, ts, seg);
  drawCloseup(img, ts);
  drawRight(ts);
  drawLanes(ts, seg);
  return ts;
};
window.printedNumbers = () => printed;
window.clearPrinted = () => { printed.length = 0; };
window.outDuration = () => A.replay.segments[A.replay.segments.length - 1].out_end;
load().then(() => { window.ready = true; }).catch(e => { window.loadError = String(e); });
