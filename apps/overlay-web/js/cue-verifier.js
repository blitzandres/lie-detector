/**
 * CueVerifier — the honest verdict line + convergence counter. The per-cue text checklist was
 * retired in favour of the Cue Polygon (+ hover); this just shows the verdict and the
 * convergence summary. It leads with CHANNELS (independent families) — the honest convergence
 * signal — not the raw cue count, which inflates with correlated face cues.
 */
import { palette } from "./theme.js";

const VERDICT_TEXT = {
  CALIBRATING: "Learning this person's baseline…",
  CLEAR: "No deception pattern",
  WATCH: "Deception-pattern risk rising",
  FLAG: "High deception-pattern risk",
};

export class CueVerifier {
  constructor(els) {
    this.verdict = els.verdict;
    this.convergence = els.convergence;
  }

  setConsensus(c) {
    const P = palette();
    const color = P.status[c.status] || P.gray;
    this.verdict.textContent = VERDICT_TEXT[c.status] || c.status;
    this.verdict.style.color = color;

    const cv = c.convergence || {};
    const burst = cv.burst ? " · burst" : "";
    // Channels first (honest convergence); raw cue count is secondary.
    this.convergence.textContent =
      `${cv.n_families || 0} channels · ${cv.n_lit || 0} cues firing${burst}`;
    this.convergence.style.color = cv.burst ? P.red : "";
  }
}
