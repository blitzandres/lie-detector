"""Two narrow, low-weight cues derived from the emotion models (see ``blitz_overlay.affect``).

An emotion by itself is not a deception signal, so the readout never votes. These two cues
only measure *incongruent* or *leaked* negative affect, and like every other cue they only
fire on a deviation from the person's own calibrated baseline.

* ``visual.masked_affect`` — a smile on the mouth while the face model reads negative
  emotion (anger, contempt, disgust, fear, sadness). Masked/falsified expressions leak the
  felt emotion (Porter & ten Brinke 2008; ten Brinke & Porter 2012).
* ``audio.vocal_negative_affect`` — the share of negative emotion the speech-emotion model
  hears in an utterance. Vocal tension is a small but replicated cue (DePaulo et al. 2003).
  Only produces when the optional voice-emotion model is enabled; otherwise it abstains.
"""
from __future__ import annotations

from blitz_overlay.affect import FACE_LABELS, VOICE_LABELS, negative_share, normalize_probs
from blitz_overlay.cues.base import CueDetector
from blitz_overlay.schemas import FeatureFrame


class MaskedAffect(CueDetector):
    """Smile intensity × negative-emotion share from the face model."""

    cue_id = "visual.masked_affect"
    direction = 1

    def measure(self, frame: FeatureFrame) -> float | None:
        if not frame.affect:
            return None
        probs = normalize_probs(frame.affect.get("probs"), FACE_LABELS)
        neg = negative_share(probs)
        if neg is None:
            return None
        bs = frame.blendshapes
        smile = max(float(bs.get("mouthSmileLeft", 0.0)), float(bs.get("mouthSmileRight", 0.0)))
        return max(0.0, min(1.0, smile)) * neg


class VocalNegativeAffect(CueDetector):
    """Negative-emotion share in the latest utterance (one sample per new utterance)."""

    cue_id = "audio.vocal_negative_affect"
    direction = 1

    def measure(self, frame: FeatureFrame) -> float | None:
        if not frame.voice_affect:
            return None
        return negative_share(normalize_probs(frame.voice_affect.get("probs"), VOICE_LABELS))

    def quality(self, frame: FeatureFrame) -> float:
        conf = (frame.voice_affect or {}).get("confidence", 0.6)
        try:
            return max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            return 0.6


AFFECT_DETECTORS = [MaskedAffect, VocalNegativeAffect]
