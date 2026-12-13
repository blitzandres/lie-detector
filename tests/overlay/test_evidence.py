"""Engine v2 evidence shaping: soft cap, persistence, emotion explain-away, common mode."""
import math

from blitz_overlay.evidence import (
    ELEVATED_Z,
    EMOTION_EXPLAINS,
    EXPRESSIVE_CUES,
    Z_CAP,
    EvidenceShaper,
    soft_cap,
)


def _run(shaper, cue_z, frames=30, step=33, probs=None):
    out = None
    for i in range(frames):
        out = shaper.shape(i * step, dict(cue_z), probs)
    return out


def test_soft_cap_is_smooth_bounded_and_sign_preserving():
    assert abs(soft_cap(0.5) - 0.5) < 0.02          # near-identity for small z
    assert soft_cap(50.0) < Z_CAP                     # never exceeds the cap
    assert soft_cap(-50.0) > -Z_CAP
    assert soft_cap(8.0) > soft_cap(4.0) > soft_cap(2.0)  # still monotonic
    assert math.isclose(soft_cap(-2.0), -soft_cap(2.0))


def test_one_frame_spike_is_not_sustained():
    sh = EvidenceShaper(emotion_rule=False, common_mode=False)
    for i in range(20):
        sh.shape(i * 33, {"visual.gaze_aversion": 0.0})
    out = sh.shape(20 * 33, {"visual.gaze_aversion": 9.0})
    c = out.cues["visual.gaze_aversion"]
    assert c.raw_z == 9.0
    assert c.sustained is False
    assert c.z < ELEVATED_Z  # a lone spike can never reach the cue threshold


def test_sustained_deviation_passes_through_capped():
    sh = EvidenceShaper(emotion_rule=False, common_mode=False)
    out = _run(sh, {"visual.gaze_aversion": 6.0})
    c = out.cues["visual.gaze_aversion"]
    assert c.sustained is True
    assert ELEVATED_Z < c.z < Z_CAP


def test_emotion_explains_matching_cues_only():
    sh = EvidenceShaper(common_mode=False)
    for _ in range(50):  # calm, mostly neutral calibration
        sh.observe_calibration({"happiness": 0.05, "neutral": 0.8, "sadness": 0.05})
    smile_cue = next(iter(EMOTION_EXPLAINS["happiness"]))
    probs = {"happiness": 0.9, "neutral": 0.05, "sadness": 0.05}
    out = _run(sh, {smile_cue: 4.0, "physio.heart_rate": 4.0}, probs=probs)
    smile = out.cues[smile_cue]
    assert smile.explained_by == "happiness"
    assert smile.discount > 0.5
    assert smile.z < out.cues["physio.heart_rate"].z
    assert out.cues["physio.heart_rate"].explained_by is None
    assert smile_cue in {c.cue_id for c in out.explained()}


def test_emotion_rule_uses_personal_calibration():
    # Someone who smiles all through calibration is not "explained" by smiling later:
    # their smile is their baseline, so the rise is small.
    sh = EvidenceShaper(common_mode=False)
    for _ in range(50):
        sh.observe_calibration({"happiness": 0.85, "neutral": 0.15})
    smile_cue = next(iter(EMOTION_EXPLAINS["happiness"]))
    out = _run(sh, {smile_cue: 4.0}, probs={"happiness": 0.9, "neutral": 0.1})
    assert out.cues[smile_cue].discount < 0.15
    assert out.cues[smile_cue].explained_by is None


def test_common_mode_removes_whole_face_expression():
    sh = EvidenceShaper(emotion_rule=False)
    expressive = sorted(EXPRESSIVE_CUES)[:6]
    out = _run(sh, {cid: 4.0 for cid in expressive})
    assert out.expression_level > 0
    # When the whole face moves together, no single expressive cue stands out.
    assert all(out.cues[cid].z < ELEVATED_Z for cid in expressive)


def test_common_mode_keeps_a_cue_that_stands_out():
    sh = EvidenceShaper(emotion_rule=False)
    expressive = sorted(EXPRESSIVE_CUES)[:5]
    z = {cid: 0.8 for cid in expressive}
    z[expressive[0]] = 9.0
    out = _run(sh, z)
    assert out.cues[expressive[0]].z > ELEVATED_Z


def test_background_noise_is_not_treated_as_whole_face_expression():
    # A lone real change (lip press at z 5) with ordinary noise (z 1.6) on other expressive
    # cues: the 4th strongest is noise, not an expression, so nothing is subtracted.
    sh = EvidenceShaper(emotion_rule=False)
    expressive = sorted(EXPRESSIVE_CUES)[:6]
    z = {cid: 1.6 for cid in expressive}
    z[expressive[0]] = 5.0
    out = _run(sh, z)
    assert out.expression_level == 0.0
    assert out.cues[expressive[0]].common_mode == 0.0
    assert out.cues[expressive[0]].z > ELEVATED_Z


def test_non_expressive_cues_ignore_common_mode():
    sh = EvidenceShaper(emotion_rule=False)
    z = {cid: 4.0 for cid in sorted(EXPRESSIVE_CUES)[:6]}
    z["physio.heart_rate"] = 4.0
    out = _run(sh, z)
    assert out.cues["physio.heart_rate"].common_mode == 0.0
    assert out.cues["physio.heart_rate"].z > ELEVATED_Z


def test_forget_clears_persistence_history():
    sh = EvidenceShaper(emotion_rule=False, common_mode=False)
    _run(sh, {"audio.tremor": 5.0})
    sh.forget({"audio.tremor"})
    out = sh.shape(10_000, {"audio.tremor": 5.0})
    assert out.cues["audio.tremor"].sustained is False
