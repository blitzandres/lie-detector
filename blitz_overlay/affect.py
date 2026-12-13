"""Affect readout — what emotion the face (and, optionally, the voice) is showing right now.

Two models feed this module:

* **Face** — HSEmotion ``enet_b0_8_va_mtl`` (EfficientNet-B0, AffectNet-8 + valence/arousal),
  run *in the browser* with onnxruntime-web. Only the 8 class probabilities and the two
  valence/arousal scalars cross the WebSocket (``FeatureFrame.affect``); the face crop never
  leaves the page.
* **Voice** — emotion2vec+ (``blitz_overlay.voice_emotion``), optional and off by default.

Honest framing: an emotion is NOT a deception signal. "Sad" or "surprised" says nothing
about truthfulness on its own, so this readout never votes. Only two narrow, low-weight
cues derived from it (masked affect, vocal negative affect — see ``cues/affect.py``) enter
the consensus, and only as deviations from the person's own baseline.
"""
from __future__ import annotations

import math

# Canonical label set = HSEmotion's AffectNet-8 order (idx_to_class in hsemotion-onnx).
FACE_LABELS: tuple[str, ...] = (
    "anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise",
)
# emotion2vec+ has no "contempt" class; "other"/"unknown" are dropped before normalizing.
VOICE_LABELS: tuple[str, ...] = (
    "anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise",
)
NEGATIVE_LABELS: frozenset[str] = frozenset({"anger", "contempt", "disgust", "fear", "sadness"})

# emotion2vec+ emits bilingual labels such as "生气/angry"; map the English half.
_EMOTION2VEC_TO_CANONICAL = {
    "angry": "anger", "disgusted": "disgust", "fearful": "fear", "happy": "happiness",
    "neutral": "neutral", "sad": "sadness", "surprised": "surprise",
}

FACE_STALE_MS = 1500     # no face reading for this long -> face affect unavailable
VOICE_STALE_MS = 8000    # voice readings are per utterance, so they stay valid longer
SMOOTH_TAU_MS = 450.0    # EMA time constant for the face readout (keeps the UI calm)
CONFIDENT = 0.40         # dominant probability needed before we call a congruence verdict
# Personal calibration (engine v2): divide each class by the person's resting probability to the
# power PERSONAL_ALPHA and renormalize (a prior correction for label shift). A resting face that
# the model reads as "sad" or "contempt" stops being reported as sad all session. Measured on
# CREMA-D clip readings (30 actors, 2,265 clips), half of each actor's neutral clips as
# calibration: 8-way accuracy 43.2% -> 54.4% (actors 1016-1030 held out: 42.9% -> 51.5%).
# See docs/EVIDENCE.md.
PERSONAL_ALPHA = 0.5
PERSONAL_MIN_READINGS = 10
PERSONAL_FLOOR = 0.02    # resting probabilities below this are treated as this

NOTE = "Emotion readout only — an emotion is not a sign of deception on its own."


def polarity(label: str | None) -> int:
    """+1 positive, -1 negative, 0 neutral/ambiguous (surprise can go either way)."""
    if label == "happiness":
        return 1
    if label in NEGATIVE_LABELS:
        return -1
    return 0


def normalize_probs(raw: dict | None, labels: tuple[str, ...]) -> dict[str, float] | None:
    """Keep known labels, drop junk (negative / NaN / non-numeric), renormalize to sum 1."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, float] = {}
    for label in labels:
        try:
            v = float(raw.get(label, 0.0))
        except (TypeError, ValueError):
            v = 0.0
        out[label] = v if math.isfinite(v) and v > 0.0 else 0.0
    total = sum(out.values())
    if total <= 0.0:
        return None
    return {k: v / total for k, v in out.items()}


def negative_share(probs: dict[str, float] | None) -> float | None:
    if not probs:
        return None
    return sum(p for k, p in probs.items() if k in NEGATIVE_LABELS)


def map_emotion2vec(labels: list, scores: list) -> dict[str, float] | None:
    """Turn emotion2vec+ (labels, scores) into canonical, renormalized probabilities."""
    raw: dict[str, float] = {}
    for label, score in zip(labels or [], scores or [], strict=False):
        english = str(label).split("/")[-1].strip().lower()
        canonical = _EMOTION2VEC_TO_CANONICAL.get(english)
        if canonical is not None:
            raw[canonical] = raw.get(canonical, 0.0) + float(score)
    return normalize_probs(raw, VOICE_LABELS)


def _clamp(v, lo=-1.0, hi=1.0) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return max(lo, min(hi, f))


def _dominant(probs: dict[str, float]) -> tuple[str, float]:
    label = max(probs, key=probs.get)
    return label, probs[label]


class AffectTracker:
    """Smooths per-frame emotion readings into a calm, honest readout for the UI."""

    def __init__(self, tau_ms: float = SMOOTH_TAU_MS):
        self.tau_ms = tau_ms
        self._face: dict[str, float] | None = None
        self._valence: float | None = None
        self._arousal: float | None = None
        self._face_ts: int | None = None
        self._face_model: str = ""
        self._voice: dict[str, float] | None = None
        self._voice_ts: int | None = None
        self._voice_model: str = ""
        self._rest_sum: dict[str, float] = {}
        self._rest_n = 0
        self.calibrating = False   # set by the session; while True, face readings teach the rest profile

    # ── personal calibration ────────────────────────────────────────────────
    def rest_profile(self) -> dict[str, float] | None:
        if self._rest_n < PERSONAL_MIN_READINGS:
            return None
        return {k: v / self._rest_n for k, v in self._rest_sum.items()}

    def personalize(self, probs: dict[str, float]) -> dict[str, float]:
        rest = self.rest_profile()
        if not rest:
            return dict(probs)
        w = {k: probs[k] / max(PERSONAL_FLOOR, rest.get(k, PERSONAL_FLOOR)) ** PERSONAL_ALPHA
             for k in probs}
        total = sum(w.values()) or 1.0
        return {k: v / total for k, v in w.items()}

    # ── inputs ──────────────────────────────────────────────────────────────
    def update_face(self, ts: int, affect: dict | None) -> None:
        if not isinstance(affect, dict):
            return
        probs = normalize_probs(affect.get("probs"), FACE_LABELS)
        if probs is None:
            return
        if self.calibrating:
            for k, v in probs.items():
                self._rest_sum[k] = self._rest_sum.get(k, 0.0) + v
            self._rest_n += 1
        valence = _clamp(affect.get("valence"))
        arousal = _clamp(affect.get("arousal"))
        stale = self._face_ts is None or ts - self._face_ts > FACE_STALE_MS or ts < self._face_ts
        if stale or self._face is None:
            self._face, self._valence, self._arousal = dict(probs), valence, arousal
        else:
            alpha = 1.0 - math.exp(-max(0, ts - self._face_ts) / self.tau_ms)
            self._face = {k: self._face[k] + alpha * (probs[k] - self._face[k]) for k in FACE_LABELS}
            self._valence = self._ema(self._valence, valence, alpha)
            self._arousal = self._ema(self._arousal, arousal, alpha)
        self._face_ts = ts
        self._face_model = str(affect.get("model", ""))[:64]

    def update_voice(self, ts: int, probs: dict[str, float] | None, model: str = "") -> None:
        probs = normalize_probs(probs, VOICE_LABELS)
        if probs is None:
            return
        self._voice, self._voice_ts, self._voice_model = probs, ts, str(model)[:64]

    @staticmethod
    def _ema(old: float | None, new: float | None, alpha: float) -> float | None:
        if new is None:
            return old
        if old is None:
            return new
        return old + alpha * (new - old)

    # ── output ──────────────────────────────────────────────────────────────
    def snapshot(self, ts: int, voice_enabled: bool = False) -> dict:
        face = {"available": False}
        if self._face is not None and self._face_ts is not None and 0 <= ts - self._face_ts <= FACE_STALE_MS:
            shown = self.personalize(self._face)
            label, conf = _dominant(shown)
            face = {
                "available": True,
                "dominant": label,
                "confidence": round(conf, 3),
                "probs": {k: round(v, 3) for k, v in shown.items()},
                "raw_probs": {k: round(v, 3) for k, v in self._face.items()},
                "personalized": self.rest_profile() is not None,
                "valence": None if self._valence is None else round(self._valence, 3),
                "arousal": None if self._arousal is None else round(self._arousal, 3),
                "model": self._face_model,
            }

        voice: dict = {"available": False, "enabled": voice_enabled}
        if self._voice is not None and self._voice_ts is not None and 0 <= ts - self._voice_ts <= VOICE_STALE_MS:
            label, conf = _dominant(self._voice)
            voice = {
                "available": True,
                "enabled": voice_enabled,
                "dominant": label,
                "confidence": round(conf, 3),
                "probs": {k: round(v, 3) for k, v in self._voice.items()},
                "age_ms": int(ts - self._voice_ts),
                "model": self._voice_model,
            }

        return {
            "face": face,
            "voice": voice,
            "congruent": self._congruence(face, voice),
            "note": NOTE,
        }

    @staticmethod
    def _congruence(face: dict, voice: dict) -> bool | None:
        """Do face and voice point the same way? None when either is missing or unsure."""
        if not (face.get("available") and voice.get("available")):
            return None
        if face["confidence"] < CONFIDENT or voice["confidence"] < CONFIDENT:
            return None
        pf, pv = polarity(face["dominant"]), polarity(voice["dominant"])
        if pf == 0 or pv == 0:
            return None
        return pf == pv
