/**
 * Holographic cue sphere: every cue is a point of light on a slowly turning globe.
 *
 * Each channel owns a band of the sphere (Face, Voice, Pulse, Words). A cue glows by its
 * shaped evidence; cues an emotion explains away show as hollow rings, so you can see that
 * the engine noticed them and chose not to count them. When several channels light at once,
 * beams connect them through the core. Drag to turn it. Pure 2D canvas, no WebGL needed.
 */
import { alpha, fitCanvas, palette } from "./theme.js";
import { cueGlow, project, rotate, sphereLayout } from "./assessment-math.js";

export class HoloSphere {
  constructor(canvas) {
    this.canvas = canvas;
    this._layout = [];
    this._rows = {};
    this._glow = {};
    this._yaw = 0.4;
    this._pitch = 0.32;
    this._spin = 0.12;          // rad/s idle rotation
    this._drag = null;
    this._running = false;
    this._last = performance.now();
    this._core = 0;
    canvas.addEventListener("pointerdown", (e) => {
      this._drag = { x: e.clientX, y: e.clientY, yaw: this._yaw, pitch: this._pitch };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!this._drag) return;
      this._yaw = this._drag.yaw + (e.clientX - this._drag.x) * 0.01;
      this._pitch = Math.max(-1.2, Math.min(1.2, this._drag.pitch + (e.clientY - this._drag.y) * 0.01));
    });
    const end = () => { this._drag = null; };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
  }

  setConsensus(c) {
    const rows = (c && c.cue_rows) || [];
    if (rows.length !== this._layout.length) this._layout = sphereLayout(rows);
    this._rows = Object.fromEntries(rows.map((r) => [r.cue_id, r]));
    this._status = c && c.status;
  }

  start() {
    if (this._running) return;
    this._running = true;
    const tick = () => { if (!this._running) return; this._draw(); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  _draw() {
    const nowT = performance.now();
    const dt = Math.min(0.1, (nowT - this._last) / 1000);
    this._last = nowT;
    if (!this._drag && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) this._yaw += this._spin * dt;

    const { ctx, w, h } = fitCanvas(this.canvas, 320, 320);
    const p = palette();
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.36;

    // Holographic shell: latitude rings + meridians
    ctx.lineWidth = 1;
    for (let lat = -60; lat <= 60; lat += 30) {
      const ring = [];
      for (let lon = 0; lon <= 360; lon += 10) {
        const la = (lat * Math.PI) / 180, lo = (lon * Math.PI) / 180;
        ring.push(project(rotate([Math.cos(la) * Math.cos(lo), Math.sin(la), Math.cos(la) * Math.sin(lo)], this._yaw, this._pitch), R, cx, cy));
      }
      strokePath(ctx, ring, p, 0.12);
    }
    for (let lon = 0; lon < 180; lon += 30) {
      const ring = [];
      for (let lat = 0; lat <= 360; lat += 10) {
        const la = (lat * Math.PI) / 180, lo = (lon * Math.PI) / 180;
        ring.push(project(rotate([Math.cos(la) * Math.cos(lo), Math.sin(la), Math.cos(la) * Math.sin(lo)], this._yaw, this._pitch), R, cx, cy));
      }
      strokePath(ctx, ring, p, 0.08);
    }

    // Points
    const pts = [];
    let litFamilies = new Set();
    for (const node of this._layout) {
      const row = this._rows[node.cue_id];
      const target = cueGlow(row);
      const g = (this._glow[node.cue_id] ?? 0) + (target - (this._glow[node.cue_id] ?? 0)) * 0.15;
      this._glow[node.cue_id] = g;
      if (g > 0.66) litFamilies.add(node.family);
      const s = project(rotate(node.pos, this._yaw, this._pitch), R, cx, cy);
      pts.push({ node, row, g, s });
    }
    pts.sort((a, b) => a.s.depth - b.s.depth);

    // Core: brightens with how many channels light together
    const coreTarget = Math.min(1, litFamilies.size / 3);
    this._core += (coreTarget - this._core) * 0.08;
    const coreColor = this._status === "FLAG" ? p.red : this._status === "WATCH" ? p.orange : p.teal;
    const core = ctx.createRadialGradient(cx, cy, 0, cx, cy, R * 0.9);
    core.addColorStop(0, alpha(coreColor, 0.10 + 0.35 * this._core));
    core.addColorStop(1, alpha(coreColor, 0));
    ctx.fillStyle = core;
    ctx.beginPath(); ctx.arc(cx, cy, R * 0.9, 0, Math.PI * 2); ctx.fill();

    // Beams from strongly lit cues into the core when 2+ channels agree
    if (litFamilies.size >= 2) {
      for (const q of pts) {
        if (q.g < 0.66) continue;
        const color = p.family[q.node.family] || p.gray;
        const grad = ctx.createLinearGradient(q.s.x, q.s.y, cx, cy);
        grad.addColorStop(0, alpha(color, 0.7 * q.g));
        grad.addColorStop(1, alpha(color, 0));
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(q.s.x, q.s.y); ctx.lineTo(cx, cy); ctx.stroke();
      }
    }

    for (const q of pts) {
      const color = p.family[q.node.family] || p.gray;
      const front = (q.s.depth + 1) / 2;   // 0 back .. 1 front
      const base = 0.18 + 0.5 * front;
      const r = (1.6 + 3.2 * q.g) * q.s.scale;
      const explained = q.row && q.row.explained_by && (q.row.raw_z || 0) >= 2;
      if (q.g > 0.05) {
        const halo = ctx.createRadialGradient(q.s.x, q.s.y, 0, q.s.x, q.s.y, r * 5);
        halo.addColorStop(0, alpha(color, 0.5 * q.g * (0.4 + 0.6 * front)));
        halo.addColorStop(1, alpha(color, 0));
        ctx.fillStyle = halo;
        ctx.beginPath(); ctx.arc(q.s.x, q.s.y, r * 5, 0, Math.PI * 2); ctx.fill();
      }
      if (explained) {
        ctx.strokeStyle = alpha(color, 0.35 + 0.4 * front);
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.arc(q.s.x, q.s.y, 4.5 * q.s.scale, 0, Math.PI * 2); ctx.stroke();
      } else {
        ctx.fillStyle = alpha(color, Math.min(1, base + q.g));
        ctx.beginPath(); ctx.arc(q.s.x, q.s.y, r, 0, Math.PI * 2); ctx.fill();
      }
    }

    // Legend
    ctx.font = `500 11px ${p.font}`;
    ctx.textBaseline = "middle";
    const legend = [["visual", "Face"], ["audio", "Voice"], ["physio", "Pulse"], ["linguistic", "Words"]];
    let lx = 10;
    for (const [fam, name] of legend) {
      ctx.fillStyle = p.family[fam];
      ctx.beginPath(); ctx.arc(lx + 4, h - 12, 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = p.secondary;
      ctx.fillText(name, lx + 12, h - 12);
      lx += ctx.measureText(name).width + 28;
    }
    ctx.strokeStyle = p.secondary;
    ctx.beginPath(); ctx.arc(lx + 4, h - 12, 4, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = p.secondary;
    ctx.fillText("explained by emotion", lx + 12, h - 12);
  }
}

function strokePath(ctx, pts, p, a) {
  for (let i = 1; i < pts.length; i += 1) {
    const d = (pts[i].depth + pts[i - 1].depth) / 2;
    ctx.strokeStyle = alpha(p.teal, a * (d > 0 ? 1.6 : 0.6));
    ctx.beginPath(); ctx.moveTo(pts[i - 1].x, pts[i - 1].y); ctx.lineTo(pts[i].x, pts[i].y); ctx.stroke();
  }
}
