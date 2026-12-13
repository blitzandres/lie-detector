"""Measured specificity multipliers for engine v2 (the "re-ranking").

Literature weights (effect size d, reliability tier) say how much a cue *should* separate lying
from truth. They say nothing about how often a cue fires on truthful people in practice, which
is what produced most false flags. This table is that missing half: a multiplier in [0.6, 1.0]
per cue, measured on truthful speech, that turns down cues that fire on ordinary emotional
talk. It never raises a cue above its literature weight, and it is never learned from deception
labels (there are none in the data we can use), so it cannot overfit to "catching liars".

How it was measured is in docs/EVIDENCE.md and scripts/rank_cues.py. Cues not listed keep 1.0.
"""
from __future__ import annotations

SPECIFICITY_VERSION = "cremad-truthful-2026-12-13"

# Fitted on CREMA-D actors 1001-1015 (802 truthful clips, engine v2 without this table).
# Mean share of scored frames each cue fired: tremor 15.6%, blink rate 15.6%, gaze fixation
# 10.3%, head acceleration 10.3%, head movement 10.1%, head velocity 9.6%, gaze aversion 6.3%,
# blink duration 3.8%, pitch 2.6%. Every other cue fired in under 2% and keeps 1.0.
SPECIFICITY: dict[str, float] = {
    "audio.tremor": 0.6,
    "visual.blink_rate": 0.6,
    "visual.gaze_aversion": 0.6,
    "visual.gaze_fixation": 0.6,
    "visual.head_acceleration": 0.6,
    "visual.head_movement": 0.6,
    "visual.head_velocity": 0.6,
    "visual.blink_duration": 0.72,
    "audio.pitch_f0": 0.88,
}


def specificity_of(cue_id: str) -> float:
    return SPECIFICITY.get(cue_id, 1.0)
