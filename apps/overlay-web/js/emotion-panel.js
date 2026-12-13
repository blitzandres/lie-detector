/**
 * EmotionPanel — the "Emotion" card + the floating chip on the camera.
 *
 * Shows the engine's smoothed affect readout (consensus.affect): the dominant emotion, all 8
 * probabilities, a valence/arousal mood map with a short trail, and (when enabled) what the
 * voice model hears and whether face and voice agree. Purely a readout: it never votes.
 */
import { alpha, fitCanvas, palette } from "./theme.js";
import { FACE_LABELS } from "./emotion-math.js";

export const EMOTION_NAME = {
  anger: "Angry", contempt: "Contempt", disgust: "Disgusted", fear: "Afraid",
  happiness: "Happy", neutral: "Neutral", sadness: "Sad", surprise: "Surprised",
};
const EMOTION_COLOR = {
  anger: "red", contempt: "indigo", disgust: "green", fear: "purple",
  happiness: "yellow", neutral: "gray", sadness: "blue", surprise: "orange",
};
const TRAIL_MS = 4000;

export function emotionColor(label, P = palette()) { return P[EMOTION_COLOR[label]] || P.gray; }

export class EmotionPanel {
  constructor(els) {
    this.els = els;   // {label, sub, orb, bars, map, voice, agree, chip, chipLabel, chipDot}
    this._rows = {};
    this._trail = [];
    this._affect = null;
    this._modelState = "loading";
    this._buildBars();
    this._running = false;
  }

  setModelState(state) { this._modelState = state; if (!this._affect) this._renderEmpty(); }

  setAffect(affect) {
    this._affect = affect || null;
    const face = affect && affect.face;
    if (!face || !face.available) { this._renderEmpty(); this._renderVoice(affect); return; }
    const P = palette();
    const color = emotionColor(face.dominant, P);
    this.els.label.textContent = EMOTION_NAME[face.dominant] || face.dominant;
    const tuned = face.personalized ? " · tuned to this face" : "";
    this.els.sub.textContent = `${Math.round(face.confidence * 100)}% confident · ${this._quadrant(face)}${tuned}`;
    this.els.orb.style.setProperty("--emotion", color);
    this.els.orb.classList.add("live");
    for (const label of FACE_LABELS) {
      const row = this._rows[label];
      const p = face.probs[label] || 0;
      row.bar.style.width = `${(p * 100).toFixed(1)}%`;
      row.bar.style.background = emotionColor(label, P);
      row.pct.textContent = `${Math.round(p * 100)}%`;
      row.li.classList.toggle("top", label === face.dominant);
    }
    if (face.valence != null && face.arousal != null) {
      const now = performance.now();
      this._trail.push({ v: face.valence, a: face.arousal, t: now });
      while (this._trail.length && now - this._trail[0].t > TRAIL_MS) this._trail.shift();
    }
    if (this.els.chip) {
      this.els.chip.hidden = false;
      this.els.chipLabel.textContent = `${EMOTION_NAME[face.dominant]} ${Math.round(face.confidence * 100)}%`;
      this.els.chipDot.style.background = color;
    }
    this._renderVoice(affect);
  }

  start() {
    if (this._running) return;
    this._running = true;
    const tick = () => { if (!this._running) return; this._drawMap(); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  _renderEmpty() {
    const msg = {
      loading: ["Loading", "Getting the emotion model ready…"],
      error: ["Unavailable", "The emotion model couldn't load. Everything else still works."],
      off: ["Off", "Emotion reading is turned off on the engine."],
    }[this._modelState] || ["Looking for a face", "Face the camera to read emotion."];
    if (this._modelState === "ready") { msg[0] = "No face"; msg[1] = "Face the camera to read emotion."; }
    this.els.label.textContent = msg[0];
    this.els.sub.textContent = msg[1];
    this.els.orb.classList.remove("live");
    for (const label of FACE_LABELS) {
      const row = this._rows[label];
      row.bar.style.width = "0%"; row.pct.textContent = "—"; row.li.classList.remove("top");
    }
    if (this.els.chip) this.els.chip.hidden = true;
  }

  _renderVoice(affect) {
    const voice = affect && affect.voice;
    const el = this.els.voice;
    if (!voice || !voice.enabled) {
      el.innerHTML = '<span class="muted">Voice emotion is off. Start the engine with ' +
        "<code>BLITZ_OVERLAY_VOICE_EMOTION=emotion2vec</code> to add it.</span>";
      this.els.agree.hidden = true;
      return;
    }
    if (!voice.available) {
      el.innerHTML = '<span class="muted">Listening… speak for a couple of seconds.</span>';
      this.els.agree.hidden = true;
      return;
    }
    const color = emotionColor(voice.dominant);
    el.innerHTML = `<span class="dot" style="background:${color}"></span>` +
      `<span class="voice-name">${EMOTION_NAME[voice.dominant] || voice.dominant}</span>` +
      `<span class="muted">${Math.round(voice.confidence * 100)}% · voice</span>`;
    const agree = affect.congruent;
    this.els.agree.hidden = agree == null;
    if (agree != null) {
      this.els.agree.textContent = agree ? "Face and voice agree" : "Face and voice differ";
      this.els.agree.className = `pill ${agree ? "pill-ok" : "pill-warn"}`;
    }
  }

  _quadrant(face) {
    const v = face.valence, a = face.arousal;
    if (v == null || a == null) return "";
    if (Math.abs(v) < 0.15 && Math.abs(a) < 0.15) return "settled";
    if (a >= 0) return v >= 0 ? "energized" : "tense";
    return v >= 0 ? "calm" : "low";
  }

  _buildBars() {
    this.els.bars.innerHTML = "";
    for (const label of FACE_LABELS) {
      const li = document.createElement("li");
      li.className = "emo-row";
      const name = document.createElement("span"); name.className = "emo-name"; name.textContent = EMOTION_NAME[label];
      const track = document.createElement("span"); track.className = "emo-track";
      const bar = document.createElement("span"); bar.className = "emo-bar"; track.appendChild(bar);
      const pct = document.createElement("span"); pct.className = "emo-pct"; pct.textContent = "—";
      li.append(name, track, pct);
      this.els.bars.appendChild(li);
      this._rows[label] = { li, bar, pct };
    }
  }

  /** Valence (x) × arousal (y) — Russell's circumplex — with a fading trail. */
  _drawMap() {
    const { ctx, w, h } = fitCanvas(this.els.map, 220, 220);
    const P = palette();
    ctx.clearRect(0, 0, w, h);
    const pad = 22, cx = w / 2, cy = h / 2, r = Math.min(w, h) / 2 - pad;
    ctx.strokeStyle = P.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, r / 2, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - r, cy); ctx.lineTo(cx + r, cy); ctx.moveTo(cx, cy - r); ctx.lineTo(cx, cy + r); ctx.stroke();

    ctx.font = `500 10px ${P.font}`; ctx.fillStyle = P.tertiary; ctx.textAlign = "center";
    ctx.fillText("Energized", cx + r * 0.62, cy - r * 0.62);
    ctx.fillText("Tense", cx - r * 0.62, cy - r * 0.62);
    ctx.fillText("Calm", cx + r * 0.62, cy + r * 0.66);
    ctx.fillText("Low", cx - r * 0.62, cy + r * 0.66);
    ctx.fillText("Arousal", cx, pad - 8);
    ctx.textAlign = "right"; ctx.fillText("Pleasant", w - 4, cy - 6);
    ctx.textAlign = "left"; ctx.fillText("Unpleasant", 4, cy - 6);
    ctx.textAlign = "left";

    const face = this._affect && this._affect.face;
    if (!face || !face.available || !this._trail.length) return;
    const color = emotionColor(face.dominant, P);
    const now = performance.now();
    const pos = (s) => ({ x: cx + s.v * r, y: cy - s.a * r });
    ctx.lineCap = "round";
    for (let i = 1; i < this._trail.length; i++) {
      const a = pos(this._trail[i - 1]), b = pos(this._trail[i]);
      const age = 1 - (now - this._trail[i].t) / TRAIL_MS;
      ctx.strokeStyle = alpha(color, Math.max(0, age) * 0.6);
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    const head = pos(this._trail[this._trail.length - 1]);
    const g = ctx.createRadialGradient(head.x, head.y, 0, head.x, head.y, 18);
    g.addColorStop(0, alpha(color, 0.45)); g.addColorStop(1, alpha(color, 0));
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(head.x, head.y, 18, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(head.x, head.y, 6, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = P.dark ? "#000" : "#fff"; ctx.lineWidth = 2; ctx.stroke();
  }
}
