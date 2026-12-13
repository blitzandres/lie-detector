"""Honest assessment: what the overlay may claim, how sure it is, and why.

The engine measures *deviation from this person's own baseline*, not lying. Published video
lie detection reaches about 55 to 68% accuracy (DOLOS 66.8%, MDPE 64.7%, SVC 2025 cross-domain
challenge winner 62.4%, DecepGPT 2026 cross-domain average 60.1%), and people manage about 54%.
So this module never produces a lie verdict. It produces:

* ``level`` — calibrating / baseline / elevated / strong, from the two-gate status.
* ``risk_interval`` — the combined deviation score with an uncertainty band that widens when
  the signal is poor or the evidence is thin.
* ``signal_quality`` — how well the engine can see and hear right now (this *can* be high).
* ``validity`` — how far a deviation says anything about truthfulness. Always "low", with the
  published numbers, because that is what the evidence supports.
* ``drivers`` — the cues that moved the score most, in plain words, with their share.
* ``explained`` — cues the engine set aside because the person's emotion explains them.
"""
from __future__ import annotations

import math

from core.fusion.bayesian_fusion import compute_llr, cue_weight
from core.fusion.specificity import specificity_of

CAVEAT = ("Deviation from this person's own baseline, not proof of lying. Published video lie "
          "detection is 55 to 68% accurate; people are about 54%.")

VALIDITY = {
    "rating": "low",
    "published_accuracy": [0.55, 0.68],
    "human_accuracy": 0.54,
    "sources": ["DOLOS (ICCV 2023)", "MDPE (2024)", "SVC 2025 challenge", "DecepGPT (2026)"],
}

LEVELS = {
    "CALIBRATING": ("calibrating", "Learning this person's baseline"),
    "CLEAR": ("baseline", "In line with their baseline"),
    "WATCH": ("elevated", "Some change from baseline"),
    "FLAG": ("strong", "Strong change across channels"),
}

# Plain-language names for every cue the UI may show.
CUE_LABELS: dict[str, str] = {
    "visual.gaze_aversion": "Looking away", "visual.blink_rate": "Blink rate",
    "visual.brow_flash": "Brow flash", "visual.lip_press": "Lip press",
    "visual.jaw_tension": "Jaw tension", "visual.gaze_fixation": "Fixed stare",
    "visual.pupil_dilation": "Pupil size", "visual.eye_blocking": "Eye blocking",
    "visual.eye_widen": "Eyes widen", "visual.nose_wrinkle": "Nose wrinkle",
    "visual.asymmetric_smile": "One-sided smile", "visual.head_movement": "Head movement",
    "visual.eye_squint": "Squint", "visual.mouth_stretch": "Mouth stretch",
    "visual.mouth_frown": "Frown", "visual.mouth_shrug": "Mouth shrug",
    "visual.jaw_shift": "Jaw shift", "visual.jaw_drop": "Jaw drop", "visual.lip_roll": "Lip roll",
    "visual.brow_outer_raise": "Outer brow raise", "visual.contempt_asymmetry": "Contempt",
    "visual.duchenne_absence": "Smile without eyes", "visual.stress_brow": "Stress brow",
    "visual.face_asymmetry": "Face asymmetry", "visual.head_velocity": "Head speed",
    "visual.head_acceleration": "Head jerk", "visual.blink_duration": "Long blinks",
    "visual.facial_rigidity": "Frozen face", "visual.microexpression_burst": "Micro-expression",
    "visual.masked_affect": "Masked emotion", "physio.heart_rate": "Heart rate",
    "audio.pitch_f0": "Voice pitch", "audio.pause_ratio": "Pauses", "audio.tremor": "Voice tremor",
    "audio.vocal_negative_affect": "Negative tone",
    "linguistic.sensory_detail_poverty": "Few sensory details",
    "linguistic.pronoun_avoidance": "Avoids \"I\"", "linguistic.distancing_language": "Distancing words",
    "linguistic.filler_ratio": "Fillers", "linguistic.qualifier_overload": "Hedging",
    "linguistic.negative_emotion_density": "Negative words",
    "linguistic.lexical_diversity_drop": "Repetitive wording",
}

FAMILY_LABELS = {"visual": "Face", "audio": "Voice", "physio": "Pulse", "linguistic": "Words"}
CORE_FAMILIES = ("visual", "audio", "physio")


def cue_label(cue_id: str) -> str:
    return CUE_LABELS.get(cue_id, cue_id.split(".")[-1].replace("_", " ").capitalize())


def signal_quality(face_confidence: float, online_families: set[str], pulse_quality: float | None,
                   calibration_progress: float) -> float:
    """0..1: can the engine see, hear and track this person well enough to compare?"""
    fam = sum(1 for f in CORE_FAMILIES if f in online_families) / len(CORE_FAMILIES)
    pulse = 0.0 if pulse_quality is None else pulse_quality
    q = 0.45 * max(0.0, min(1.0, face_confidence)) + 0.35 * fam + 0.2 * pulse
    return round(max(0.0, min(1.0, q)) * max(0.0, min(1.0, calibration_progress)), 3)


def risk_interval(risk: float, n_cues: int, quality: float) -> tuple[float, float]:
    """Uncertainty band around the deviation score.

    Width shrinks with more independent evidence and better signal, but never below ±0.10:
    the score is a heuristic posterior with fixed literature weights, not a calibrated
    probability of anything.
    """
    half = 0.10 + 0.25 * (1.0 - quality) + 0.12 / math.sqrt(1 + n_cues)
    half = min(0.45, half)
    return round(max(0.0, risk - half), 3), round(min(1.0, risk + half), 3)


def drivers(cues, top: int = 3) -> list[dict]:
    scored = []
    for c in cues:
        w = compute_llr(c) * cue_weight(c) * specificity_of(c.cue_id)
        if w > 0:
            scored.append((w, c))
    total = sum(w for w, _ in scored) or 1.0
    scored.sort(key=lambda t: t[0], reverse=True)
    return [{"cue_id": c.cue_id, "label": cue_label(c.cue_id),
             "family": FAMILY_LABELS.get(c.cue_id.split(".")[0], c.cue_id.split(".")[0]),
             "z": round(c.z_score, 2), "share": round(w / total, 3)}
            for w, c in scored[:top]]


def assess(*, status: str, risk: float, cues, online_families: set[str], face_confidence: float,
           pulse_quality: float | None, calibration_progress: float, explained=(),
           n_agree: int = 0) -> dict:
    level, headline = LEVELS.get(status, ("baseline", "In line with their baseline"))
    quality = signal_quality(face_confidence, online_families, pulse_quality, calibration_progress)
    lo, hi = risk_interval(risk, len(cues), quality)
    if status == "CALIBRATING":
        lo, hi = 0.0, 1.0
    return {
        "level": level,
        "headline": headline,
        "risk": round(risk, 3),
        "risk_interval": [lo, hi],
        "signal_quality": quality,
        "validity": VALIDITY,
        "channels_agreeing": n_agree,
        "drivers": [] if status == "CALIBRATING" else drivers(cues),
        "explained": [
            {"cue_id": e.cue_id, "label": cue_label(e.cue_id), "by": e.explained_by,
             "discount": round(e.discount, 2)}
            for e in sorted(explained, key=lambda e: e.raw_z, reverse=True)[:4]
        ],
        "caveat": CAVEAT,
    }
