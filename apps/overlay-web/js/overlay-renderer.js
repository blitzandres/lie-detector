import { regionCenter } from "./regions.js";
import { alpha, palette } from "./theme.js";

const STATUS_LABEL = { CALIBRATING: "Calibrating", CLEAR: "Clear", WATCH: "Watch", FLAG: "Flag" };
const FAMILY_LABEL = { visual: "Face", audio: "Voice", linguistic: "Words", physio: "Pulse" };

export class OverlayRenderer {
  constructor(canvas, panelEls) {
    this.canvas = canvas; this.ctx = canvas.getContext("2d");
    this.panel = panelEls; this.lastConsensus = null;
  }

  setConsensus(c) { this.lastConsensus = c; this._renderPanel(c); }

  draw(landmarks) {
    const ctx = this.ctx, w = this.canvas.width, h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);
    const c = this.lastConsensus;
    if (!c || !landmarks) return;
    const P = palette();
    const color = P.status[c.status] || P.gray;
    for (const cue of c.active_cues) {
      const pt = regionCenter(cue.region, landmarks, w, h);
      if (!pt) continue;
      const radius = 26 + Math.min(40, Math.abs(cue.z) * 6);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
      ctx.strokeStyle = alpha(color, 0.85); ctx.lineWidth = 2.5; ctx.stroke();
      // The overlay canvas is mirrored with the video; un-mirror the label so it reads normally.
      const label = cue.cue_id.split(".").pop().replace(/_/g, " ");
      ctx.save();
      ctx.translate(pt.x - radius - 6, pt.y);
      ctx.scale(-1, 1);
      ctx.font = `600 12px ${P.font}`;
      ctx.fillStyle = "#fff";
      ctx.shadowColor = "rgba(0,0,0,0.55)"; ctx.shadowBlur = 4;
      ctx.fillText(label, 0, 4);
      ctx.restore();
    }
    if (c.flag) this._redPulse();
  }

  _redPulse() {
    const t = (Date.now() % 1000) / 1000;
    this.ctx.strokeStyle = alpha(palette().red, 0.8 - t * 0.6);
    this.ctx.lineWidth = 8 + t * 10;
    this.ctx.strokeRect(4, 4, this.canvas.width - 8, this.canvas.height - 8);
  }

  _renderPanel(c) {
    const P = palette();
    const color = P.status[c.status] || P.gray;
    document.documentElement.style.setProperty("--status", color);
    document.documentElement.dataset.status = (c.status || "").toLowerCase();
    this.panel.status.textContent = STATUS_LABEL[c.status] || c.status;
    if (this.panel.riskValue) this.panel.riskValue.textContent = `${Math.round(c.risk * 100)}%`;
    this.panel.risk.style.width = `${Math.round(c.risk * 100)}%`;
    this.panel.agree.textContent = `${c.n_agree} of ${c.n_required} channels agree`;
    this.panel.message.textContent = c.message || "";
    this.panel.voters.innerHTML = "";
    for (const f of c.families) {
      const li = document.createElement("li");
      li.className = `voter ${f.wired ? "wired" : "unwired"} ${f.vote ? "voting" : ""}`;
      // Set the CSS custom property for status color on the row
      li.style.setProperty("--status-color", color);

      // Online dot
      const dot = document.createElement("span");
      dot.className = `voter-dot${f.online ? " online" : ""}`;

      // Family name
      const name = document.createElement("span");
      name.className = "voter-name";
      name.textContent = FAMILY_LABEL[f.name] || f.name;

      // Activity bar (only meaningful for wired online families)
      const barWrap = document.createElement("span");
      barWrap.className = "voter-bar-wrap";
      const bar = document.createElement("span");
      bar.className = "voter-bar";
      bar.style.width = `${Math.round((f.activity || 0) * 100)}%`;
      barWrap.appendChild(bar);

      // State label
      const label = document.createElement("span");
      label.className = "voter-label";
      if (!f.wired) {
        label.textContent = "—";           // em dash for unwired
      } else if (f.vote) {
        label.textContent = "Flag";
      } else if (f.online) {
        label.textContent = "Live";
      } else {
        label.textContent = "Idle";
      }

      li.appendChild(dot);
      li.appendChild(name);
      li.appendChild(barWrap);
      li.appendChild(label);
      this.panel.voters.appendChild(li);
    }
  }
}
