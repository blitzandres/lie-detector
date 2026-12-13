/**
 * Live signal timeline: the last 60 seconds at a glance.
 *
 * Top: the deviation score as a line with its uncertainty as a soft band, coloured where
 * it crossed into "elevated" or "strong". Middle: one lane per channel (Face, Voice, Pulse,
 * Words) whose brightness is that channel's activity, solid when it voted. Bottom: heart rate.
 * Pure consumer of the consensus payload (risk, assessment.risk_interval, families, physio).
 */
import { alpha, fitCanvas, palette } from "./theme.js";
import { SeriesBuffer, timelineSample } from "./assessment-math.js";

const LANES = [["visual", "Face"], ["audio", "Voice"], ["physio", "Pulse"], ["linguistic", "Words"]];

export class SignalTimeline {
  constructor(canvas, spanMs = 60000) {
    this.canvas = canvas;
    this.buf = new SeriesBuffer(spanMs);
    this._running = false;
  }

  setConsensus(c) {
    if (!c || !Number.isFinite(c.ts)) return;
    this.buf.push(c.ts, timelineSample(c));
  }

  start() {
    if (this._running) return;
    this._running = true;
    const tick = () => { if (!this._running) return; this._draw(); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  _draw() {
    const { ctx, w, h } = fitCanvas(this.canvas, 600, 220);
    const p = palette();
    ctx.clearRect(0, 0, w, h);
    const last = this.buf.latest;
    const left = 52, right = 8;
    const plotW = w - left - right;
    const riskH = Math.round(h * 0.48), laneTop = riskH + 14, laneH = 14, laneGap = 6;
    const hrTop = laneTop + LANES.length * (laneH + laneGap) + 6, hrH = Math.max(18, h - hrTop - 4);

    ctx.font = `500 11px ${p.font}`;
    ctx.fillStyle = p.secondary;
    ctx.textBaseline = "middle";

    // Risk grid lines at the engine's thresholds (0.45 watch, 0.65 gate)
    ctx.save();
    ctx.translate(left, 4);
    for (const [v, lbl] of [[0.45, "watch"], [0.65, "gate"]]) {
      const y = (riskH - 4) * (1 - v);
      ctx.strokeStyle = p.grid;
      ctx.setLineDash([2, 5]);
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(plotW, y); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = p.tertiary;
      ctx.fillText(lbl, -left + 6, y);
    }
    if (!last) {
      ctx.fillStyle = p.tertiary;
      ctx.textAlign = "center";
      ctx.fillText("Waiting for the engine…", plotW / 2, riskH / 2);
      ctx.textAlign = "left";
      ctx.restore();
      return;
    }
    const now = last.ts;
    const items = this.buf.items;
    const H = riskH - 4;

    // Uncertainty band
    ctx.beginPath();
    let open = false;
    const upper = [], lower = [];
    for (const it of items) {
      if (it.lo == null || it.hi == null || it.risk == null) continue;
      const x = this.buf.xOf(it.ts, now, plotW);
      upper.push([x, H * (1 - it.hi)]);
      lower.push([x, H * (1 - it.lo)]);
    }
    if (upper.length > 1) {
      upper.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      for (let i = lower.length - 1; i >= 0; i -= 1) ctx.lineTo(lower[i][0], lower[i][1]);
      ctx.closePath();
      ctx.fillStyle = alpha(p.blue, p.dark ? 0.16 : 0.1);
      ctx.fill();
      open = true;
    }

    // Risk line, coloured per sample by where it sits
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    let prev = null;
    for (const it of items) {
      if (it.risk == null) { prev = null; continue; }
      const x = this.buf.xOf(it.ts, now, plotW), y = H * (1 - it.risk);
      if (prev) {
        ctx.strokeStyle = it.status === "FLAG" ? p.red : it.status === "WATCH" ? p.orange : p.green;
        ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(x, y); ctx.stroke();
      }
      prev = [x, y];
    }
    if (!open && !prev) {
      ctx.fillStyle = p.tertiary;
      ctx.textAlign = "center";
      ctx.fillText("Calibrating · learning their baseline", plotW / 2, H / 2);
      ctx.textAlign = "left";
    }
    ctx.restore();

    // Channel lanes
    LANES.forEach(([fam, label], li) => {
      const y = laneTop + li * (laneH + laneGap);
      ctx.fillStyle = p.secondary;
      ctx.fillText(label, 6, y + laneH / 2);
      ctx.fillStyle = p.fill;
      roundRect(ctx, left, y, plotW, laneH, laneH / 2);
      ctx.fill();
      const color = p.family[fam] || p.gray;
      for (let i = 1; i < items.length; i += 1) {
        const v = items[i].fams ? items[i].fams[fam] : null;
        if (v == null || v <= 0.02) continue;
        const x0 = left + this.buf.xOf(items[i - 1].ts, now, plotW);
        const x1 = left + this.buf.xOf(items[i].ts, now, plotW);
        ctx.fillStyle = alpha(color, v >= 1 ? 0.95 : 0.15 + 0.6 * v);
        ctx.fillRect(x0, y + 2, Math.max(1, x1 - x0 + 0.5), laneH - 4);
      }
    });

    // Heart rate
    const bpms = items.filter((it) => it.bpm != null).map((it) => it.bpm);
    ctx.fillStyle = p.secondary;
    ctx.fillText("Pulse", 6, hrTop + hrH / 2);
    if (bpms.length > 1) {
      const lo = Math.min(...bpms) - 4, hi = Math.max(...bpms) + 4;
      ctx.strokeStyle = p.pink;
      ctx.lineWidth = 1.5;
      for (const seg of this.buf.segments("bpm", now, plotW, hrH, { min: lo, max: hi })) {
        ctx.beginPath();
        seg.forEach(([x, y], i) => (i ? ctx.lineTo(left + x, hrTop + y) : ctx.moveTo(left + x, hrTop + y)));
        ctx.stroke();
      }
      ctx.fillStyle = p.tertiary;
      ctx.textAlign = "right";
      ctx.fillText(`${Math.round(bpms[bpms.length - 1])} bpm`, w - right, hrTop + 6);
      ctx.textAlign = "left";
    }

    // Time axis hint
    ctx.fillStyle = p.tertiary;
    ctx.textAlign = "left";
    ctx.fillText(`−${Math.round(this.buf.spanMs / 1000)}s`, left, h - 6);
    ctx.textAlign = "right";
    ctx.fillText("now", w - right, h - 6);
    ctx.textAlign = "left";
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
