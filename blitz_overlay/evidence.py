"""Evidence shaping: turn raw baseline deviations into evidence that survives honest scrutiny.

The video backtest (CREMA-D, 7,442 truthful acted clips) showed the v1 engine raising a FLAG on
about half of all truthful clips, mostly because ordinary emotional expression and speech look
like deception cues when every deviation from a calm baseline counts. This module is the fix.
It sits between ``RollingBaseline.normalize`` (raw robust z per cue) and the Bayesian fusion,
and applies four rules, each one a known failure mode of naive "deviation = lie" scoring:

1. **Bounded evidence (soft cap).** A calm baseline has a tiny spread, so an ordinary smile can
   score z = 40. No single cue may contribute more than ``cap`` standard deviations; the cap is
   smooth (``cap * tanh(z / cap)``) so ordering is preserved.
2. **Persistence.** Blendshapes flicker. A cue only counts when it stays elevated for most of a
   short window (default: 60% of the last 800 ms); its evidence is the sustained level, not the
   peak frame.
3. **Explained by emotion (the Othello error).** If the face model shows an emotion rising well
   above this person's own calibration level, the facial and vocal cues that *are* that emotion
   (a smile during happiness, a frown during sadness, pitch rise during anger or fear) are
   discounted. Ekman's "Othello error" is exactly this mistake: reading an honest person's
   emotion as a sign of lying. Discounted cues stay visible in the UI, labelled with the reason.
4. **Whole-face expression (common mode).** When many independent facial cues fire together,
   that is one expression (or speech), not many independent leaks. The shared component is
   subtracted from each expressive facial cue, like a differential amplifier rejecting noise
   present on both inputs. This works without the face-emotion model.

Nothing here learns from data at runtime, and none of it uses deception labels. The constants
were chosen to stop false alarms on truthful emotional speech (CREMA-D, see docs/EVIDENCE.md),
never tuned for a hit rate.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

# ── tunables (documented in docs/EVIDENCE.md) ────────────────────────────────────────────
Z_CAP = 3.0                 # soft ceiling on any one cue's evidence, in robust SDs
SUSTAIN_MS = 800            # persistence window
SUSTAIN_FRACTION = 0.6      # share of frames in the window that must be elevated
ELEVATED_Z = 2.0            # what "elevated" means inside the persistence window
EMOTION_FULL_DISCOUNT = 0.45  # rise in an emotion's probability (vs calibration) for max discount
EMOTION_MAX_DISCOUNT = 0.85   # strongest discount an emotion can apply to a cue it explains
COMMON_MODE_MIN_CUES = 4    # at least this many expressive cues elevated => whole-face expression
COMMON_MODE_WEIGHT = 1.0    # how much of the shared level to subtract

# AffectNet-8 emotion -> the cues whose movement *is* that emotion's display (FACS-based:
# Ekman & Friesen; Cohn et al.), plus the vocal cues that emotional arousal drives.
EMOTION_EXPLAINS: dict[str, frozenset[str]] = {
    "happiness": frozenset({
        "visual.asymmetric_smile", "visual.duchenne_absence", "visual.eye_squint",
        "visual.mouth_stretch", "visual.jaw_drop", "visual.face_asymmetry",
        "visual.contempt_asymmetry", "visual.mouth_shrug", "visual.masked_affect",
        "visual.head_movement", "visual.head_velocity", "audio.pitch_f0",
    }),
    "anger": frozenset({
        "visual.stress_brow", "visual.lip_press", "visual.jaw_tension", "visual.nose_wrinkle",
        "visual.eye_squint", "visual.eye_widen", "visual.mouth_stretch", "visual.lip_roll",
        "visual.mouth_frown", "visual.jaw_drop", "visual.face_asymmetry", "visual.head_movement",
        "visual.head_velocity", "visual.head_acceleration", "visual.facial_rigidity",
        "audio.pitch_f0", "audio.tremor", "audio.vocal_negative_affect",
    }),
    "disgust": frozenset({
        "visual.nose_wrinkle", "visual.mouth_frown", "visual.contempt_asymmetry",
        "visual.mouth_shrug", "visual.lip_roll", "visual.eye_squint", "visual.face_asymmetry",
        "visual.asymmetric_smile", "visual.stress_brow", "visual.lip_press",
        "audio.vocal_negative_affect",
    }),
    "contempt": frozenset({
        "visual.contempt_asymmetry", "visual.asymmetric_smile", "visual.face_asymmetry",
        "visual.mouth_shrug", "audio.vocal_negative_affect",
    }),
    "sadness": frozenset({
        "visual.mouth_frown", "visual.stress_brow", "visual.brow_outer_raise",
        "visual.mouth_shrug", "visual.lip_press", "visual.lip_roll", "visual.facial_rigidity",
        "audio.pause_ratio", "audio.tremor", "audio.vocal_negative_affect",
    }),
    "fear": frozenset({
        "visual.eye_widen", "visual.brow_outer_raise", "visual.brow_flash", "visual.stress_brow",
        "visual.mouth_stretch", "visual.lip_press", "visual.jaw_drop", "visual.blink_rate",
        "audio.pitch_f0", "audio.tremor", "audio.vocal_negative_affect",
    }),
    "surprise": frozenset({
        "visual.brow_flash", "visual.brow_outer_raise", "visual.eye_widen", "visual.jaw_drop",
        "visual.mouth_stretch", "visual.head_movement",
    }),
}

# Facial cues that move with any expression or with speech (the common-mode pool). Eye-gaze,
# blink, pupil and head-pose cues are deliberately excluded: they are not expression muscles.
EXPRESSIVE_CUES: frozenset[str] = frozenset({
    "visual.brow_flash", "visual.lip_press", "visual.jaw_tension", "visual.eye_widen",
    "visual.nose_wrinkle", "visual.asymmetric_smile", "visual.eye_squint", "visual.mouth_stretch",
    "visual.mouth_frown", "visual.mouth_shrug", "visual.jaw_shift", "visual.jaw_drop",
    "visual.lip_roll", "visual.brow_outer_raise", "visual.contempt_asymmetry",
    "visual.duchenne_absence", "visual.stress_brow", "visual.face_asymmetry",
    "visual.microexpression_burst", "visual.facial_rigidity",
})

PLAIN_LABELS: dict[str, str] = {
    "happiness": "happiness", "anger": "anger", "disgust": "disgust", "contempt": "contempt",
    "sadness": "sadness", "fear": "fear", "surprise": "surprise",
}


def soft_cap(z: float, cap: float = Z_CAP) -> float:
    """Smooth ceiling: ~z for small z, approaches ``cap`` for large z. Sign-preserving."""
    if cap <= 0:
        return z
    return cap * math.tanh(z / cap)


@dataclass
class ShapedCue:
    cue_id: str
    raw_z: float          # directed robust z straight from the baseline
    z: float              # evidence after all four rules (what fusion sees)
    sustained: bool
    explained_by: str | None = None   # emotion that explains this cue, if discounted
    discount: float = 0.0             # 0..1 fraction removed by the emotion rule
    common_mode: float = 0.0          # amount subtracted as whole-face expression

    def to_dict(self) -> dict:
        return {
            "cue_id": self.cue_id, "raw_z": round(self.raw_z, 3), "z": round(self.z, 3),
            "sustained": self.sustained, "explained_by": self.explained_by,
            "discount": round(self.discount, 3), "common_mode": round(self.common_mode, 3),
        }


@dataclass
class ShapedEvidence:
    cues: dict[str, ShapedCue] = field(default_factory=dict)
    expression_level: float = 0.0          # shared facial activity this frame (common mode)
    emotion_excess: dict[str, float] = field(default_factory=dict)  # rise vs calibration

    def z(self, cue_id: str) -> float:
        c = self.cues.get(cue_id)
        return c.z if c else 0.0

    def explained(self) -> list[ShapedCue]:
        return [c for c in self.cues.values() if c.explained_by and c.raw_z >= ELEVATED_Z]


class EvidenceShaper:
    """Stateful per-session shaper. Call ``observe_calibration`` while calibrating and
    ``shape`` afterwards, once per frame."""

    def __init__(self, cap: float = Z_CAP, sustain_ms: int = SUSTAIN_MS,
                 sustain_fraction: float = SUSTAIN_FRACTION, emotion_rule: bool = True,
                 common_mode: bool = True):
        self.cap = cap
        self.sustain_ms = sustain_ms
        self.sustain_fraction = sustain_fraction
        self.emotion_rule = emotion_rule
        self.common_mode = common_mode
        self._hist: dict[str, deque[tuple[int, float]]] = {}
        self._emo_sum: dict[str, float] = {}
        self._emo_n = 0

    # ── calibration: learn this person's resting emotion profile ─────────────────────────
    def observe_calibration(self, face_probs: dict[str, float] | None) -> None:
        if not face_probs:
            return
        for k, v in face_probs.items():
            self._emo_sum[k] = self._emo_sum.get(k, 0.0) + float(v)
        self._emo_n += 1

    def emotion_baseline(self) -> dict[str, float]:
        if not self._emo_n:
            return {}
        return {k: v / self._emo_n for k, v in self._emo_sum.items()}

    def _emotion_excess(self, face_probs: dict[str, float] | None) -> dict[str, float]:
        if not face_probs:
            return {}
        base = self.emotion_baseline()
        # Without a calibration profile, assume a neutral resting face (small prior per class).
        return {k: max(0.0, float(v) - base.get(k, 0.10)) for k, v in face_probs.items()
                if k in EMOTION_EXPLAINS}

    # ── per-frame shaping ─────────────────────────────────────────────────────────────────
    def _sustained_level(self, cue_id: str, ts: int, z: float) -> tuple[float, bool]:
        dq = self._hist.setdefault(cue_id, deque())
        dq.append((ts, z))
        cutoff = ts - self.sustain_ms
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        vals = sorted(v for _, v in dq)
        n = len(vals)
        elevated = sum(1 for v in vals if v >= ELEVATED_Z)
        sustained = n >= 3 and elevated / n >= self.sustain_fraction
        # Sustained level = the value that `sustain_fraction` of the window meets or exceeds.
        idx = max(0, min(n - 1, int(math.floor((1.0 - self.sustain_fraction) * (n - 1)))))
        return vals[idx], sustained

    def shape(self, ts: int, directed_z: dict[str, float],
              face_probs: dict[str, float] | None = None) -> ShapedEvidence:
        out = ShapedEvidence()
        excess = self._emotion_excess(face_probs) if self.emotion_rule else {}
        out.emotion_excess = {k: round(v, 3) for k, v in excess.items() if v > 0.05}

        capped = {cid: soft_cap(z, self.cap) for cid, z in directed_z.items()}

        # Rule 4: common mode across expressive facial cues (computed on capped values).
        if self.common_mode:
            pos = sorted((z for cid, z in capped.items() if cid in EXPRESSIVE_CUES and z > 0),
                         reverse=True)
            # Only a real whole-face expression counts: at least COMMON_MODE_MIN_CUES expressive
            # cues elevated at once. Below that, the 4th strongest is just noise, and subtracting
            # it hid a lone, genuine change (a planted lip press at raw z 5-8 shaped to z 1.1).
            if len(pos) >= COMMON_MODE_MIN_CUES and pos[COMMON_MODE_MIN_CUES - 1] >= ELEVATED_Z:
                # Shared level = the 4th strongest expressive cue: what "everything" is doing.
                out.expression_level = pos[COMMON_MODE_MIN_CUES - 1]

        for cid, z in capped.items():
            cm = 0.0
            if cid in EXPRESSIVE_CUES and out.expression_level > 0:
                cm = min(max(z, 0.0), COMMON_MODE_WEIGHT * out.expression_level)
            z_cm = z - cm

            # Rule 3: emotion explains the cue.
            explained_by, discount = None, 0.0
            for emo, cues in EMOTION_EXPLAINS.items():
                if cid in cues and excess.get(emo, 0.0) > 0:
                    d = EMOTION_MAX_DISCOUNT * min(1.0, excess[emo] / EMOTION_FULL_DISCOUNT)
                    if d > discount:
                        explained_by, discount = emo, d
            z_em = z_cm * (1.0 - discount) if z_cm > 0 else z_cm

            # Rule 2: persistence, applied to the explained/cm-corrected evidence.
            level, sustained = self._sustained_level(cid, ts, z_em)
            final = level if sustained else min(level, ELEVATED_Z * 0.99)
            out.cues[cid] = ShapedCue(
                cue_id=cid, raw_z=directed_z[cid], z=final, sustained=sustained,
                explained_by=explained_by if discount >= 0.15 else None,
                discount=discount, common_mode=cm,
            )
        return out

    def forget(self, cue_ids: set[str]) -> None:
        """Drop persistence history for cues that went offline (avoids stale windows)."""
        for cid in cue_ids:
            self._hist.pop(cid, None)
