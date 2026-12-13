/**
 * Assessment card: the confidence ring plus the honest "why" around it.
 *
 * The ring shows the deviation score as a dot on a 270° track, with a soft band for its
 * uncertainty interval, so a reading is never shown as one precise number. Around it: the
 * plain-language level, which cues drove it, which cues an emotion explains away, signal
 * quality, the heart rate trace and the validity caveat from the engine (assessment payload).
 */
import { alpha, fitCanvas, palette } from "./theme.js";
import { bandText, levelTone, pulsePath, ringArcs } from "./assessment-math.js";

const EASE = 0.12;

export class AssessmentCard {
  constructor(els) {
    this.els = els;          // {ring, headline, band, quality, qualityBar, drivers, explained, caveat, bpm, pulse, engine}
    this._target = { risk: 0, lo: 0, hi: 1, level: "calibrating" };
    this._shown = { risk: 0, lo: 0, hi: 1 };
    this._wave = [];
    this._running = false;
    this._t0 = performance.now();
  }

  start() {
    if (this._running) return;
    this._running = true;
    const tick = () => {
      if (!this._running) return;
      this._drawRing();
      this._drawPulse();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  setConsensus(c) {
    const a = (c && c.assessment) || null;
    if (!a || !a.level) return;
    const [lo, hi] = a.risk_interval || [0, 1];
    this._target = { risk: a.risk ?? c.risk ?? 0, lo, hi, level: a.level };
    const e = this.els;
    e.headline.textContent = a.headline || "";
    e.headline.dataset.tone = levelTone(a.level);
    e.band.textContent = a.level === "calibrating"
      ? "Learning this person's baseline"
      : `Deviation ${Math.round((a.risk || 0) * 100)}% · likely range ${bandText(a.risk_interval)}`;
    const q = Math.round((a.signal_quality || 0) * 100);
    e.quality.textContent = `${q}%`;
    e.qualityBar.style.width = `${q}%`;
    e.qualityBar.dataset.tone = q >= 70 ? "green" : q >= 40 ? "orange" : "red";
    this._renderDrivers(a.drivers || []);
    this._renderExplained(a.explained || [], a.emotion_shift || {});
    if (e.caveat && a.caveat) e.caveat.textContent = a.caveat;
    if (e.engine) e.engine.textContent = c.engine ? `Engine ${c.engine}` : "";

    const p = c.physio || {};
    if (Number.isFinite(p.bpm)) {
      e.bpm.textContent = `${Math.round(p.bpm)}`;
      e.bpmSub.textContent = `bpm · signal ${Math.round((p.quality || 0) * 100)}%`;
      this._wave = p.wave || [];
    } else {
      e.bpm.textContent = "—";
      e.bpmSub.textContent = "Finding a pulse in the skin colour…";
      this._wave = [];
    }
  }

  _renderDrivers(drivers) {
    const ul = this.els.drivers;
    ul.replaceChildren();
    if (!drivers.length) {
      const li = document.createElement("li");
      li.className = "driver empty";
      li.textContent = "Nothing stands out from their baseline.";
      ul.append(li);
      return;
    }
    for (const d of drivers) {
      const li = document.createElement("li");
      li.className = "driver";
      li.dataset.family = (d.family || "").toLowerCase();
      const name = document.createElement("span");
      name.className = "driver-name";
      name.textContent = d.label;
      const fam = document.createElement("span");
      fam.className = "driver-family";
      fam.textContent = d.family;
      const track = document.createElement("span");
      track.className = "driver-track";
      const bar = document.createElement("span");
      bar.className = "driver-bar";
      bar.style.width = `${Math.round((d.share || 0) * 100)}%`;
      track.append(bar);
      const pct = document.createElement("span");
      pct.className = "driver-pct";
      pct.textContent = `${Math.round((d.share || 0) * 100)}%`;
      li.append(name, fam, track, pct);
      ul.append(li);
    }
  }

  _renderExplained(items, shift) {
    const box = this.els.explained;
    box.replaceChildren();
    const top = Object.entries(shift).sort((a, b) => b[1] - a[1])[0];
    if (!items.length && !top) { box.hidden = true; return; }
    box.hidden = false;
    const lead = document.createElement("span");
    lead.className = "explained-lead";
    lead.textContent = top ? `More ${top[0]} than at rest, so these count less:` : "Counted less:";
    box.append(lead);
    for (const it of items) {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.title = `${Math.round((it.discount || 0) * 100)}% discounted, explained by ${it.by}`;
      chip.textContent = it.label;
      box.append(chip);
    }
  }

  _drawRing() {
    const canvas = this.els.ring;
    const { ctx, w, h } = fitCanvas(canvas, 220, 220);
    const p = palette();
    const s = this._shown, t = this._target;
    for (const k of ["risk", "lo", "hi"]) s[k] += (t[k] - s[k]) * EASE;
    const arcs = ringArcs(s.risk, [s.lo, s.hi]);
    const cx = w / 2, cy = h / 2 + 6, r = Math.min(w, h) * 0.4;
    const tone = p[levelTone(t.level)] || p.gray;
    const time = (performance.now() - this._t0) / 1000;
    ctx.clearRect(0, 0, w, h);

    // Track
    ctx.lineCap = "round";
    ctx.lineWidth = 14;
    ctx.strokeStyle = p.fill;
    ctx.beginPath(); ctx.arc(cx, cy, r, arcs.start, arcs.end); ctx.stroke();

    // Uncertainty band: wide, soft, slightly shimmering so it never reads as a hard edge
    const grad = ctx.createLinearGradient(cx - r, cy, cx + r, cy);
    grad.addColorStop(0, alpha(tone, 0.18));
    grad.addColorStop(0.5 + 0.5 * Math.sin(time * 1.4) * 0.4, alpha(tone, 0.42));
    grad.addColorStop(1, alpha(tone, 0.18));
    ctx.strokeStyle = grad;
    ctx.beginPath(); ctx.arc(cx, cy, r, arcs.bandStart, Math.max(arcs.bandStart + 0.01, arcs.bandEnd)); ctx.stroke();

    // Ticks at the published accuracy bounds would mislead (they are accuracies, not scores),
    // so the only marks are quarter ticks.
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = p.grid;
    for (let i = 0; i <= 4; i += 1) {
      const ang = arcs.start + (arcs.end - arcs.start) * (i / 4);
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(ang) * (r - 14), cy + Math.sin(ang) * (r - 14));
      ctx.lineTo(cx + Math.cos(ang) * (r - 9), cy + Math.sin(ang) * (r - 9));
      ctx.stroke();
    }

    // Score dot with a glow
    if (t.level !== "calibrating") {
      const dx = cx + Math.cos(arcs.value) * r, dy = cy + Math.sin(arcs.value) * r;
      const glow = ctx.createRadialGradient(dx, dy, 0, dx, dy, 22);
      glow.addColorStop(0, alpha(tone, 0.55));
      glow.addColorStop(1, alpha(tone, 0));
      ctx.fillStyle = glow;
      ctx.beginPath(); ctx.arc(dx, dy, 22, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = p.dark ? "#fff" : "#fff";
      ctx.beginPath(); ctx.arc(dx, dy, 8, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = tone;
      ctx.beginPath(); ctx.arc(dx, dy, 5, 0, Math.PI * 2); ctx.fill();
    } else {
      // Calibrating: a slow orbit instead of a number
      const ang = arcs.start + ((time * 0.35) % 1) * (arcs.end - arcs.start);
      ctx.fillStyle = alpha(tone, 0.9);
      ctx.beginPath(); ctx.arc(cx + Math.cos(ang) * r, cy + Math.sin(ang) * r, 5, 0, Math.PI * 2); ctx.fill();
    }

    // Centre text
    ctx.textAlign = "center";
    ctx.fillStyle = p.text;
    ctx.font = `700 40px ${p.font}`;
    const big = t.level === "calibrating" ? "···" : `${Math.round(s.risk * 100)}`;
    ctx.fillText(big, cx, cy + 8);
    ctx.font = `500 12px ${p.font}`;
    ctx.fillStyle = p.secondary;
    ctx.fillText(t.level === "calibrating" ? "calibrating" : "deviation", cx, cy + 28);
    ctx.font = `500 11px ${p.font}`;
    ctx.fillStyle = p.tertiary;
    ctx.fillText("baseline", cx - r * 0.78, cy + r * 0.9);
    ctx.fillText("strong", cx + r * 0.78, cy + r * 0.9);
  }

  _drawPulse() {
    const canvas = this.els.pulse;
    if (!canvas) return;
    const { ctx, w, h } = fitCanvas(canvas, 160, 44);
    const p = palette();
    ctx.clearRect(0, 0, w, h);
    const pts = pulsePath(this._wave, w, h, 4);
    if (pts.length < 2) {
      ctx.strokeStyle = p.grid;
      ctx.setLineDash([3, 4]);
      ctx.beginPath(); ctx.moveTo(4, h / 2); ctx.lineTo(w - 4, h / 2); ctx.stroke();
      ctx.setLineDash([]);
      return;
    }
    const g = ctx.createLinearGradient(0, 0, w, 0);
    g.addColorStop(0, alpha(p.pink, 0.15));
    g.addColorStop(1, p.pink);
    ctx.strokeStyle = g;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
    const [lx, ly] = pts[pts.length - 1];
    ctx.fillStyle = p.pink;
    ctx.beginPath(); ctx.arc(lx, ly, 3, 0, Math.PI * 2); ctx.fill();
  }
}
